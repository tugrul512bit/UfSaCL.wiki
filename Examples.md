## Polynomial Curve Fitting

```C++
#include"UfSaCL.h"
#include<vector>
#include<iostream>
// polynomial curve-fitting sample with 20000 data points & 5 polynomial coefficients
// normally this would take too much time on just single-thread version but it completes in 12 seconds with a low-end GPU and a high-end CPU
int main()
{
    try
    {
        // trying to approximate square-root algorithm, using a polynomial
        // y = f(x)
        const int N = 20000;
        std::vector<float> dataPointsX;
        std::vector<float> dataPointsY;
        for (int i = 0; i < N; i++)
        {
            float x = i  / (float) N;
            float y = std::sqrt(x);
            dataPointsX.push_back(x);
            dataPointsY.push_back(y);
        }

        UFSACL::UltraFastSimulatedAnnealing<4, 10000> sim(
            std::string("#define NUM_POINTS ") + std::to_string(N) + 
            std::string(
            R"(
                // 256 threads looping "numLoopIter" times to compute NUM_POINTS data points error (energy)
                const int numLoopIter = (NUM_POINTS / WorkGroupThreads) + 1;
                for(int i=0;i<numLoopIter;i++)
                {
                    const int loopId = threadId + WorkGroupThreads * i;
                    if(loopId < NUM_POINTS)
                    {

                        // building the polynomial y = c0 + x * c1 + x^2 * c2 + x^3 * c3

                        // powers of x
                        float x = dataPointsX[loopId];
                        float x1 = x; 
                        float x2 = x1 * x1;
                        float x3 = x2 * x1;

                        // coefficients, after scaling of normalized parameters
                        float c0 = (parameters[0] - 0.5f)*1000.0f; // (-500,+500) range
                        float c1 = (parameters[1] - 0.5f)*1000.0f; // (-500,+500) range
                        float c2 = (parameters[2] - 0.5f)*1000.0f; // (-500,+500) range
                        float c3 = (parameters[3] - 0.5f)*1000.0f; // (-500,+500) range

                        // approximation
                        float yApproximation = (((c3 * x) + c2) * x + c1) * x + c0; // y = c0 + x1 * c1 + x2 * c2 + x3 * c3 but with more precision

                        // data point value
                        float yReal = dataPointsY[loopId];

                        // the higher the difference, the higher the energy
                        float diff = yApproximation - yReal;
                        energy += diff * diff;
                    }
                }
        )"));

        sim.addUserInput("dataPointsX", dataPointsX);
        sim.addUserInput("dataPointsY", dataPointsY);
        sim.build();
        std::vector<float> prm = sim.run(1, 0.001, 1.1,25,false,false,true);
        
        std::cout << "y = " << (prm[0]-0.5f)*1000.0f << " + (" << (prm[1] - 0.5f) * 1000.0f << " * x) + " << " (" << (prm[2] - 0.5f) * 1000.0f << " * x^2) + " << " (" << (prm[3] - 0.5f) * 1000.0f << " * x^3)" << std::endl;
        
        

    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl;
    }
    return 0;
}
```

output:

```
lower energy found: 1.75101e+06
lower energy found: 1.52596e+06
lower energy found: 951886
lower energy found: 761903
lower energy found: 195567
lower energy found: 143722
lower energy found: 114922
lower energy found: 100038
lower energy found: 29285.3
lower energy found: 24811
lower energy found: 19638.6
lower energy found: 14366.7
lower energy found: 10771.8
lower energy found: 6012.03
lower energy found: 3056.63
lower energy found: 2108.7
lower energy found: 345.006
lower energy found: 151.965
lower energy found: 139.157
lower energy found: 120.271
lower energy found: 30.9334
lower energy found: 11.9296
lower energy found: 5.53305
lower energy found: 4.17349
lower energy found: 4.13678
lower energy found: 2.7069
lower energy found: 2.5829
y = 0.12207 + (1.92475 * x) +  (-1.92082 * x^2) +  (0.888824 * x^3)
```
the result is partially overlapping with graph of square-root function in range (0,1).