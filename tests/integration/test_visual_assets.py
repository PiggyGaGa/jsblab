"""VIS-013–015, TST-398/399: shared aircraft descriptions and visual mesh loading."""

import json
import struct
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from jsblab.asset_zoo import (
    VisualMesh,
    list_aircraft,
    load_aircraft,
    load_aircraft_asset,
    load_aircraft_description,
)
from jsblab.entity import AircraftEntityCfg, PistonAircraftCfg
from jsblab.viewer.flight_scene import FlightViserScene
from jsblab.viewer.viewer_config import ViewerConfig
from jsblab.viewer.visual_mesh import load_visual_glb
from jsbsim_torch import FlightState


class AircraftDescriptionTests(unittest.TestCase):
    def test_registered_assets_resolve_both_resources_and_keep_raw_dynamics_api(self):
        model = load_aircraft_asset("c172p")
        self.assertEqual(model.dynamics_path.name, "c172p.xml")
        self.assertEqual(model.visual.path.name, "c172-common.ac")
        self.assertEqual(model.visual.path.parent.parent, model.dynamics_path.parent)
        self.assertTrue(model.visual.path.is_file())
        self.assertEqual(load_aircraft("c172p").aircraft.path, model.dynamics_path)
        self.assertIsNone(load_aircraft_asset("c172r").visual)

    def test_descriptor_supports_relative_paths_and_rejects_root_escape(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            descriptor = root / "model.xml"
            template = (
                '<aircraft version="1"><jsbsim file="model-fdm.xml"/>'
                '<visual><origin xyz="1 2 3" rpy="0 0 1"/>'
                '<geometry><mesh file="{}" scale="2"/></geometry></visual></aircraft>'
            )
            descriptor.write_text(template.format("mesh.obj"))
            asset = load_aircraft_description("model.xml", asset_root=root)
            self.assertEqual(asset.visual.path, root / "mesh.obj")
            self.assertEqual(asset.visual.origin_frd_m, (1, 2, 3))
            self.assertEqual(asset.visual.scale, 2)
            descriptor.write_text(template.format("../mesh.obj"))
            with self.assertRaisesRegex(ValueError, "outside asset root"):
                load_aircraft_description("model.xml", asset_root=root)

    def test_direct_glb_uses_file_bytes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.glb"
            path.write_bytes(b"test GLB payload")
            visual = VisualMesh(path, (0, 0, 0), (0, 0, 0), 1)
            self.assertEqual(load_visual_glb(visual), b"test GLB payload")

    def test_registered_glider_uses_shared_entity_and_obj_conversion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "aircraft" / "SGS"
            folder.mkdir(parents=True)
            assets = load_aircraft_asset("c172p").asset_root
            copyfile(assets / "aircraft/SGS/SGS.xml", folder / "SGS.xml")
            descriptor = folder / "model.xml"
            descriptor.write_text(
                '<aircraft version="1"><jsbsim file="SGS.xml"/>'
                '<visual><geometry><mesh file="glider.obj" scale="2"/>'
                "</geometry></visual></aircraft>"
            )
            (folder / "glider.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            registry = {"aircraft": {"SGS": {"xml": "aircraft/SGS/model.xml"}}}
            with patch("jsblab.asset_zoo.catalog._catalog", return_value=registry):
                self.assertIn("SGS", list_aircraft())
                asset = load_aircraft_asset("SGS", asset_root=root)
                self.assertEqual(asset.dynamics_path, folder / "SGS.xml")
                self.assertEqual(
                    load_aircraft("SGS", asset_root=root).aircraft.path,
                    asset.dynamics_path,
                )
                cfg = AircraftEntityCfg(aircraft="SGS", asset_root=root)
                self.assertEqual(cfg.get_aircraft_asset(), asset)
                self.assertEqual(cfg.get_visual_model(), asset.visual)
                self.assertEqual(asset.visual.scale, 2)
                server = MagicMock()
                FlightViserScene(
                    server,
                    ViewerConfig(aircraft_scale=1),
                    visual=cfg.get_visual_model(),
                )
            data = server.scene.add_glb.call_args.args[1]
            self.assertEqual(data[:4], b"glTF")
            self.assertEqual(server.scene.add_glb.call_args.kwargs["scale"], 2)
            server.scene.add_box.assert_not_called()

    def test_piston_profile_uses_same_descriptor_selection(self):
        asset = load_aircraft_asset("c172p")
        cfg = PistonAircraftCfg(aircraft="c172p")
        self.assertEqual(cfg.get_aircraft_asset(), asset)
        self.assertEqual(cfg.get_visual_model(), asset.visual)


class VisualSceneTests(unittest.TestCase):
    def test_real_c172p_ac_is_converted_in_memory_with_embedded_textures(self):
        visual = load_aircraft_asset("c172p").visual
        data = load_visual_glb(visual)
        magic, version, length, json_length, chunk_type = struct.unpack_from(
            "<4sIIII", data
        )
        self.assertEqual((magic, version, length), (b"glTF", 2, len(data)))
        self.assertEqual(chunk_type, 0x4E4F534A)
        gltf = json.loads(data[20 : 20 + json_length])
        self.assertTrue(gltf["meshes"])
        self.assertTrue(gltf["images"])
        self.assertTrue(all("bufferView" in image for image in gltf["images"]))
        self.assertTrue(all("uri" not in image for image in gltf["images"]))

    def test_mesh_loaded_once_and_offset_tracks_selected_cg(self):
        visual = VisualMesh(Path("demo.ac"), (1, 2, 3), (0, 0, 0), 2)
        server = MagicMock()
        with patch(
            "jsblab.viewer.flight_scene.load_visual_glb", return_value=b"glTF"
        ) as load:
            scene = FlightViserScene(
                server, ViewerConfig(aircraft_scale=3), visual=visual
            )
            load.assert_called_once_with(visual)
            server.scene.add_box.assert_not_called()
            server.scene.add_glb.assert_called_once_with(
                "/aircraft/mesh", b"glTF", scale=6, wxyz=(1.0, 0.0, 0.0, 0.0)
            )
            state = FlightState.zeros(1)
            env = SimpleNamespace(
                sim=SimpleNamespace(
                    read_state=MagicMock(return_value=state),
                    read_mass_sample=MagicMock(
                        return_value=SimpleNamespace(
                            cg_body=torch.tensor([[0.0, 0, 0], [0.5, 1.0, 2.0]])
                        )
                    ),
                ),
                runtime=SimpleNamespace(episodes=torch.tensor([0, 0])),
                common_step_counter=1,
            )
            scene.sample(env, 1)
            np.testing.assert_allclose(scene._mesh.position, [1.5, 3, 3])
            state.position_ned[0] = torch.tensor([4.0, 5.0, -6.0])
            env.common_step_counter += 1
            scene.sample(env, 1)
            scene.set_mode("Trajectory")
            np.testing.assert_allclose(scene._aircraft.position, [5, 4, 6])
            load.assert_called_once()
