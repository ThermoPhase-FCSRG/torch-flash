// Numerical probe for the study 49 verification script. The package name
// permits calling the same package-private ideal routine as PropertiesGERG.
// Compile only in a temporary directory against the installed NeqSim JAR.
package neqsim.thermo.util.gerg;

import java.util.Locale;
import java.util.Scanner;
import org.netlib.util.doubleW;

public final class GergReferenceProbe {
    private static doubleW[] outputs(int size) {
        doubleW[] values = new doubleW[size];
        for (int i = 0; i < size; i++) {
            values[i] = new doubleW(0.0);
        }
        return values;
    }

    public static void main(String[] args) {
        GERG2008 model = new GERG2008();
        model.SetupGERG();
        try (Scanner input = new Scanner(System.in).useLocale(Locale.ROOT)) {
            while (input.hasNextDouble()) {
                double temperature = input.nextDouble();
                double density = input.nextDouble() / 1000.0;  // mol/m³ to mol/L
                double[] x = new double[22];  // NeqSim indexes the components from 1.
                for (int i = 1; i <= 21; i++) {
                    x[i] = input.nextDouble();
                }
                doubleW[] ideal = outputs(3);
                model.Alpha0GERG(temperature, density, x, ideal);
                // Kunz and Wagner (2012), Eqs. (19)-(21) in the ideal limit.
                double h = model.RGERG * temperature * (1.0 + ideal[1].val);
                double s = model.RGERG * (ideal[1].val - ideal[0].val);
                doubleW[] y = outputs(16);
                model.PropertiesGERG(temperature, density, x, y[0], y[1], y[2], y[3],
                        y[4], y[5], y[6], y[7], y[8], y[9], y[10], y[11], y[12],
                        y[13], y[14], y[15]);
                // Public kernel outputs H, S and P. Convert kPa to Pa.
                System.out.println(h + " " + s + " " + y[7].val + " " + y[8].val
                        + " " + 1000.0 * y[0].val);
            }
        }
    }
}
