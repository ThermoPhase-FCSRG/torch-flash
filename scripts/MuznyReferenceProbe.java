// Supply the same mass density to both transport correlations. PhaseSrkEos
// holds pure hydrogen and temperature only. No cubic density solve is run.
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import neqsim.physicalproperties.methods.commonphasephysicalproperties.viscosity.MuznyViscosityMethod;
import neqsim.physicalproperties.system.PhysicalProperties;
import neqsim.thermo.phase.PhaseSrkEos;

public final class MuznyReferenceProbe extends PhaseSrkEos {
    private double massDensity;

    @Override
    public double getDensity_Leachman() {
        return massDensity;  // kg/m^3, supplied by the Python generator
    }

    public static void main(String[] args) throws Exception {
        var phase = new MuznyReferenceProbe();
        phase.addComponent("hydrogen", 1.0, 1.0, 0);
        var viscosity = new MuznyViscosityMethod(new PhysicalProperties(phase) {});
        try (var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = input.readLine()) != null) {
                String[] fields = line.split(" ");
                phase.setTemperature(Double.parseDouble(fields[0]));  // K
                phase.massDensity = Double.parseDouble(fields[1]);
                System.out.println(viscosity.calcViscosity());  // Pa s
            }
        }
    }
}
