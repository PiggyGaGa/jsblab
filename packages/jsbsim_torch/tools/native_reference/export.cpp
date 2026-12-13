// TST-312/357: call the unmodified JSBSim baseline modules and C172P model.
// This executable ONLY generates reference data; it never calls the Torch code.
#include <FGFDMExec.h>
#include <FGJSBBase.h>
#include <input_output/FGPropertyManager.h>
#include <input_output/FGXMLParse.h>
#include <math/FGColumnVector3.h>
#include <math/FGFunction.h>
#include <math/FGMatrix33.h>
#include <math/FGQuaternion.h>
#include <math/FGTable.h>
#include <models/FGAccelerations.h>
#include <models/FGPropulsion.h>
#include <models/atmosphere/FGStandardAtmosphere.h>
#include <models/propulsion/FGEngine.h>
#include <models/propulsion/FGPropeller.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace JSBSim;

namespace {
// Exact international-foot conversion, also used by math/units.py. JSBSim's
// equivalent FGJSBBase::fttom is protected and is not a public exporter API.
constexpr double kFeetToMeters = 0.3048;

void number(std::ostream& out, double value) {
  if (!std::isfinite(value)) throw std::runtime_error("Nonfinite native reference value");
  out << value;
}
void quoted(std::ostream& out, const std::string& text) {
  out << '"';
  for (unsigned char c : text) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 32) throw std::runtime_error("Unexpected control character");
        out << static_cast<char>(c);
    }
  }
  out << '"';
}
template<typename Values>
void array(std::ostream& out, const Values& values) {
  out << '[';
  bool first = true;
  for (double value : values) {
    if (!first) out << ',';
    first = false;
    number(out, value);
  }
  out << ']';
}
void vector3(std::ostream& out, const FGColumnVector3& v) {
  array(out, std::array<double, 3>{v(1), v(2), v(3)});
}
void quaternion(std::ostream& out, const FGQuaternion& q) {
  array(out, std::array<double, 4>{q(1), q(2), q(3), q(4)});
}
void matrix(std::ostream& out, const FGMatrix33& m) {
  out << '[';
  for (unsigned int r=1; r<=3; ++r) {
    if (r > 1) out << ',';
    array(out, std::array<double, 3>{m(r,1), m(r,2), m(r,3)});
  }
  out << ']';
}

void rotations(std::ostream& out) {
  const std::vector<std::array<double, 3>> angles = {
    {0., 0., 0.}, {0., 0., 1.5707963267948966},
    {.3, -.4, .7}, {-1.2, .6, -2.}, {.4, 1.5707962267948966, -.8}};
  out << "\"rotations\":[";
  bool first=true;
  for (const auto& a : angles) {
    if (!first) out << ',';
    first=false;
    FGQuaternion q(a[0], a[1], a[2]);
    FGColumnVector3 rate(.2, -.3, .4);
    out << "{\"euler_rad\":"; array(out, a);
    out << ",\"omega_rad_s\":"; vector3(out, rate);
    out << ",\"quaternion_wxyz\":"; quaternion(out, q);
    out << ",\"body_to_ned\":"; matrix(out, q.GetTInv());
    out << ",\"quaternion_dot\":"; quaternion(out, q.GetQDot(rate));
    out << '}';
  }
  out << ']';
}

void tables(std::ostream& out) {
  FGTable one(3);
  one << -2. << 3. << 0. << 1. << 5. << 4.;
  const std::vector<double> queries = {-10., -2., -1., 0., 2., 5., 10.};
  out << "\"table1d\":{\"rows\":[-2,0,5],\"values\":[3,1,4],\"queries\":";
  array(out, queries);
  out << ",\"expected\":[";
  for (size_t i=0; i<queries.size(); ++i) {
    if (i) out << ',';
    number(out, one.GetValue(queries[i]));
  }
  out << "]},\"table2d\":{\"rows\":[0,2],\"columns\":[-1,3,5],"
         "\"values\":[[1,4,9],[2,5,7]],\"queries\":[";
  FGTable two(2, 3);
  two << -1. << 3. << 5. << 0. << 1. << 4. << 9. << 2. << 2. << 5. << 7.;
  const std::vector<std::array<double, 2>> pairs = {
    {-1.,-2.}, {0.,-1.}, {1.,1.}, {2.,3.}, {3.,6.}, {.3,4.}};
  for (size_t i=0; i<pairs.size(); ++i) {
    if (i) out << ',';
    array(out, pairs[i]);
  }
  out << "],\"expected\":[";
  for (size_t i=0; i<pairs.size(); ++i) {
    if (i) out << ',';
    number(out, two.GetValue(pairs[i][0], pairs[i][1]));
  }
  out << "]}";
}

void functions(std::ostream& out, FGFDMExec& exec) {
  const std::string xml =
    "<functions><function name=\"reference/function\"><sum>"
    "<product><value>2.5</value><property>reference/x</property></product>"
    "<sqrt><property>reference/y</property></sqrt>"
    "<sin><property>reference/x</property></sin>"
    "<quotient><value>1</value><property>reference/y</property></quotient>"
    "</sum></function></functions>";
  auto properties = exec.GetPropertyManager();
  auto x = properties->GetNode("reference/x", true);
  auto y = properties->GetNode("reference/y", true);
  std::istringstream input(xml);
  FGXMLParse parser;
  readXML(input, parser);
  auto document = parser.GetDocument();
  FGFunction function(&exec, document->FindElement("function"));
  out << "\"functions\":{\"xml\":"; quoted(out, xml);
  out << ",\"samples\":[";
  const std::vector<std::array<double, 2>> values = {{-2.,4.}, {0.,.5}, {2.,3.}};
  for (size_t i=0; i<values.size(); ++i) {
    if (i) out << ',';
    x->setDoubleValue(values[i][0]); y->setDoubleValue(values[i][1]);
    out << "{\"properties\":{\"reference/x\":"; number(out, values[i][0]);
    out << ",\"reference/y\":"; number(out, values[i][1]);
    out << "},\"expected\":{\"reference/function\":"; number(out, function.GetValue());
    out << "}}";
  }
  out << "]}";
}

void atmosphere(std::ostream& out, FGFDMExec& exec) {
  auto model = std::dynamic_pointer_cast<FGStandardAtmosphere>(exec.GetAtmosphere());
  if (!model) throw std::runtime_error("Expected native standard atmosphere");
  // All input altitudes are GEOMETRIC metres. Include both sides of layer changes.
  const std::vector<double> heights = {-500.,0.,1000.,5000.,11019.,11020.,20063.,20064.,
                                       32161.,47350.,51413.,71802.,80000.};
  out << "\"atmosphere\":[";
  for (size_t i=0; i<heights.size(); ++i) {
    if (i) out << ',';
    const double ft = heights[i]/kFeetToMeters;
    out << "{\"altitude_m\":"; number(out, heights[i]);
    out << ",\"temperature_rankine\":"; number(out, model->GetStdTemperature(ft));
    out << ",\"pressure_psf\":"; number(out, model->GetStdPressure(ft));
    out << ",\"density_slug_ft3\":"; number(out, model->GetStdDensity(ft));
    out << ",\"sound_speed_fps\":"; number(out, model->GetSoundSpeed(ft));
    out << '}';
  }
  out << ']';
}

void accelerations(std::ostream& out, FGFDMExec& exec) {
  auto model = exec.GetAccelerations();
  std::vector<LagrangeMultiplier*> no_contacts;
  out << "\"accelerations\":[";
  for (int i=0; i<3; ++i) {
    if (i) out << ',';
    const FGColumnVector3 angles(.1*i, -.2*i, .3*i);
    FGQuaternion q(angles);
    model->in = FGAccelerations::Inputs{};
    auto& in = model->in;
    in.J = FGMatrix33(2.,.25,.1, .25,3.,-.2, .1,-.2,4.);
    in.Jinv = in.J.Inverse();
    in.Ti2b = in.Tec2b = q.GetT(); in.Tb2i = q.GetTInv();
    in.Tec2i = FGMatrix33(1.,0.,0., 0.,1.,0., 0.,0.,1.);
    in.Mass = 5.+i;
    in.Force = FGColumnVector3(10.+i,-3.,2.);
    in.Moment = FGColumnVector3(.5,-1.,2.);
    in.vUVW = FGColumnVector3(50.,2.*i,-4.);
    in.vPQR = in.vPQRi = FGColumnVector3(.2,-.1,.3);
    in.vGravAccel = FGColumnVector3(0.,0.,9.80665/kFeetToMeters);
    in.vOmegaPlanet = FGColumnVector3(0.,0.,0.);
    in.MultipliersList = &no_contacts;
    // Public module API, not the executive scheduler or an aircraft trajectory.
    model->InitializeDerivatives();
    out << "{\"euler_rad\":"; vector3(out, angles);
    out << ",\"mass_slug\":"; number(out, in.Mass);
    out << ",\"inertia_slug_ft2\":"; matrix(out, in.J);
    out << ",\"velocity_fps\":"; vector3(out, in.vUVW);
    out << ",\"omega_rad_s\":"; vector3(out, in.vPQR);
    out << ",\"force_lbf\":"; vector3(out, in.Force);
    out << ",\"moment_lbf_ft\":"; vector3(out, in.Moment);
    out << ",\"gravity_fps2\":"; vector3(out, in.vGravAccel);
    out << ",\"velocity_dot_fps2\":"; vector3(out, model->GetUVWdot());
    out << ",\"omega_dot_rad_s2\":"; vector3(out, model->GetPQRdot());
    out << '}';
  }
  // Do not leave a dangling pointer in the executive-owned module.
  model->in.MultipliersList = nullptr;
  out << ']';
}
void c172_trace(std::ostream& out, FGFDMExec& exec, const std::string& root) {
  constexpr double dt = 1.0 / 60.0;
  constexpr int steps = 12;
  constexpr double rpm = 2400.0;
  constexpr double throttle = 0.8;
  constexpr double mixture = 0.8;
  exec.SetRootDir(SGPath(root));
  exec.SetAircraftPath(SGPath("aircraft"));
  exec.SetEnginePath(SGPath("engine"));
  exec.SetSystemsPath(SGPath("systems"));
  if (!exec.LoadModel("c172p")) throw std::runtime_error("Cannot load baseline C172P");
  exec.DisableOutput();
  exec.Setdt(dt);
  exec.SetPropertyValue("ic/h-sl-ft", 5000.0);
  exec.SetPropertyValue("ic/psi-true-deg", 270.0);
  exec.SetPropertyValue("ic/u-fps", 202.536);
  if (!exec.RunIC()) throw std::runtime_error("C172P initialization failed");
  exec.SetPropertyValue("fcs/throttle-cmd-norm", throttle);
  exec.SetPropertyValue("fcs/mixture-cmd-norm", mixture);
  auto propulsion = exec.GetPropulsion();
  propulsion->InitRunning(0);
  exec.SetPropertyValue("fcs/throttle-cmd-norm", throttle);
  exec.SetPropertyValue("fcs/mixture-cmd-norm", mixture);
  auto engine = propulsion->GetEngine(0);
  auto propeller = dynamic_cast<FGPropeller*>(engine->GetThruster());
  if (!propeller) throw std::runtime_error("C172P fixed-pitch propeller is missing");
  propeller->SetRPM(rpm);
  out << ",\"c172p\":{\"physics_dt\":"; number(out, dt);
  out << ",\"throttle\":"; number(out, throttle);
  out << ",\"mixture\":"; number(out, mixture);
  out << ",\"samples\":[";
  for (int step = 0; step <= steps; ++step) {
    if (step != 0) {
      out << ',';
      if (!exec.Run()) throw std::runtime_error("C172P simulation stopped before the trace ended");
    }
    out << "{\"altitude_ft\":"; number(out, exec.GetPropertyValue("position/h-sl-ft"));
    out << ",\"velocity_fps\":";
    array(out, std::array<double, 3>{exec.GetPropertyValue("velocities/u-fps"),
      exec.GetPropertyValue("velocities/v-fps"), exec.GetPropertyValue("velocities/w-fps")});
    out << ",\"rates_rad_s\":";
    array(out, std::array<double, 3>{exec.GetPropertyValue("velocities/p-rad_sec"),
      exec.GetPropertyValue("velocities/q-rad_sec"), exec.GetPropertyValue("velocities/r-rad_sec")});
    out << ",\"shaft_rpm\":"; number(out, propeller->GetRPM());
    out << ",\"engine_power_ft_lb_s\":"; number(out, engine->GetPowerAvailable());
    out << ",\"propeller_thrust_lbf\":"; number(out, propeller->GetThrust());
    out << ",\"fuel_lb\":";
    array(out, std::array<double, 2>{exec.GetPropertyValue("propulsion/tank[0]/contents-lbs"),
      exec.GetPropertyValue("propulsion/tank[1]/contents-lbs")});
    out << '}';
  }
  out << "]}";
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2 && argc != 3) {
      throw std::runtime_error("Usage: jsbsim_native_reference OUTPUT.json [BASELINE_ASSET_ROOT]");
    }
    FGJSBBase::debug_lvl = 0;
    FGFDMExec exec;
    std::ofstream out(argv[1]);
    if (!out) throw std::runtime_error("Cannot open reference output");
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    out << "{\"schema_version\":1,\"upstream\":{\"repository\":\"https://github.com/JSBSim-Team/jsbsim\","
           "\"version\":\"1.3.3\",\"tag\":\"v1.3.3\",\"commit\":\"" REFERENCE_COMMIT "\"},"
           "\"generator\":{\"name\":\"jsbsim-native-reference\",\"exporter_sha256\":\"" EXPORTER_SHA256 "\","
           "\"native_version\":";
    quoted(out, FGJSBBase::GetVersion());
    out << ",\"compiler\":"; quoted(out, __VERSION__);
    out << "},\"scope\":{\"aircraft_loaded\":" << (argc == 3 ? "true" : "false")
        << ",\"planet_rotation\":" << (argc == 3 ? "true" : "false") << ","
           "\"contacts\":false,\"dry_standard_atmosphere\":true},";
    rotations(out); out << ','; tables(out); out << ',';
    functions(out, exec); out << ','; atmosphere(out, exec); out << ',';
    accelerations(out, exec);
    if (argc == 3) {
      FGFDMExec aircraft_exec;
      c172_trace(out, aircraft_exec, argv[2]);
    }
    out << "}\n";
    out.flush();
    if (!out) throw std::runtime_error("Reference output write failed");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
