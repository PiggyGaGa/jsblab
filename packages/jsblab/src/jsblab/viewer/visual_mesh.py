"""Load static aircraft meshes into Viser's GLB scene representation."""

import numpy as np

from jsblab.asset_zoo import VisualMesh


def load_visual_glb(visual: VisualMesh) -> bytes:
    """Pass GLB through or adapt Assimp geometry into a trimesh scene in memory."""
    if visual.path.suffix.lower() == ".glb" and not visual.excluded_nodes:
        return visual.path.read_bytes()

    import assimp_py
    import trimesh
    from PIL import Image

    if visual.path.suffix.lower() == ".gltf" and not visual.excluded_nodes:
        return trimesh.load_scene(visual.path).export(file_type="glb")

    source = assimp_py.import_file(
        str(visual.path),
        assimp_py.Process_Triangulate
        | assimp_py.Process_JoinIdenticalVertices
        | assimp_py.Process_GenSmoothNormals,
    )
    scene = trimesh.Scene()
    meshes = {}
    materials = {}
    images = {}
    excluded = set(visual.excluded_nodes)

    def material_for(index):
        if index in materials:
            return materials[index]
        data = source.materials[index]
        rgb = np.asarray(data.get("COLOR_DIFFUSE", (1.0, 1.0, 1.0)))[:3]
        opacity = float(data.get("OPACITY", 1.0))
        color = np.clip(np.append(rgb, opacity), 0.0, 1.0)
        texture = None
        textures = data.get("TEXTURES", {}).get(assimp_py.TextureType_DIFFUSE, ())
        if textures:
            name = textures[0]
            if name.startswith("*"):
                raise ValueError(
                    f"Embedded texture {name!r} requires a GLB visual source."
                )
            path = (visual.path.parent / name).resolve()
            if path not in images:
                with Image.open(path) as image:
                    images[path] = image.convert(
                        "RGBA"
                        if "A" in image.getbands() or "transparency" in image.info
                        else "RGB"
                    )
            texture = images[path]
        has_alpha = (
            texture is not None
            and "A" in texture.getbands()
            and texture.getchannel("A").getextrema()[0] < 255
        )
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=color,
            baseColorTexture=texture,
            metallicFactor=0.0,
            roughnessFactor=1.0,
            alphaMode="BLEND" if opacity < 1.0 or has_alpha else "OPAQUE",
            doubleSided=True,
        )
        materials[index] = material
        return material

    def geometry_for(index):
        if index in meshes:
            return meshes[index]
        mesh = source.meshes[index]
        vertices = np.asarray(mesh.vertices).reshape(-1, 3)
        faces = np.asarray(mesh.indices)
        if faces.size != mesh.num_faces * 3:
            raise ValueError(f"Visual mesh {mesh.name!r} contains non-triangle faces.")
        normals = (
            None if mesh.normals is None else np.asarray(mesh.normals).reshape(-1, 3)
        )
        if mesh.texcoords:
            uv = np.asarray(mesh.texcoords[0]).reshape(-1, mesh.num_uv_components[0])
            if uv.shape[1] < 2:
                raise ValueError(
                    f"Visual mesh {mesh.name!r} requires two-dimensional texture UVs."
                )
            uv = uv[:, :2]
        else:
            # Viser merges GLB primitives for instancing. Untextured parts
            # need the same vertex attributes as textured parts (VIS-016).
            uv = np.zeros((len(vertices), 2), dtype=np.float32)
        geometry = trimesh.Trimesh(
            vertices=vertices,
            faces=faces.reshape(-1, 3),
            vertex_normals=normals,
            visual=trimesh.visual.TextureVisuals(
                uv=uv, material=material_for(mesh.material_index)
            ),
            process=False,
        )
        meshes[index] = geometry
        return geometry

    def add_node(node, parent_transform):
        if node.name in excluded:
            return
        transform = parent_transform @ np.asarray(node.transformation, dtype=float)
        for index in node.mesh_indices:
            scene.add_geometry(
                geometry_for(index),
                node_name=f"{node.name}/{len(scene.graph.nodes)}",
                transform=transform,
            )
        for child in node.children:
            add_node(child, transform)

    add_node(source.root_node, np.eye(4))
    if not scene.geometry:
        raise ValueError(f"Visual mesh has no renderable geometry: {visual.path}")
    return scene.export(file_type="glb")
