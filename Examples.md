## Polynomial Curve Fitting

```C++
#include"UfSaCL.h"
#include<vector>
#include<iostream>
// polynomial curve-fitting sample with 200000 data points & 4 polynomial coefficients
// normally this would take too much time on just single-thread version but it completes in 1.6 seconds with RTX4070 + RTX4060ti
int main()
{
    try
    {
        // trying to approximate square-root algorithm in (0,1) input range by a polynomial
        // y = f(x) = y = c0 + x * c1 + x^2 * c2 + x^3 * c3
        const int N = 200000;
        std::vector<float> dataPointsX;
        std::vector<float> dataPointsY;
        for (int i = 0; i < N; i++)
        {
            float x = i / (float)N;
            float y = std::sqrt(x);
            dataPointsX.push_back(x);
            dataPointsY.push_back(y);
        }

        // 4 parameters: c0,c1,c2,c3 of polynomial y = c0 + c1*x + c2*x^2 + c3*x^3
        // 100000 clones in parallel
        UFSACL::UltraFastSimulatedAnnealing<4, 10000> sim(
            std::string("#define NUM_POINTS ") + std::to_string(N) +
            std::string(
                R"(
                // 256 threads looping "nIter" times to compute NUM_POINTS data points error (energy)
                const int nIter = (NUM_POINTS / WorkGroupThreads) + 1;
                for(int i=0;i<nIter;i++)
                {
                    const int loopId = threadId + WorkGroupThreads * i;
                    if(loopId < NUM_POINTS)
                    {

                        // building the polynomial y = c0 + x * c1 + x^2 * c2 + x^3 * c3

                        // powers of x
                        float x = dataPointsX[loopId];


                        // coefficients, after scaling of normalized parameters
                        float c0 = (parameters[0] - 0.5f)*1000.0f; // (-500,+500) range
                        float c1 = (parameters[1] - 0.5f)*1000.0f; // (-500,+500) range
                        float c2 = (parameters[2] - 0.5f)*1000.0f; // (-500,+500) range
                        float c3 = (parameters[3] - 0.5f)*1000.0f; // (-500,+500) range

                        // approximation
                        float yApproximation = (((c3 * x) + c2) * x + c1) * x + c0;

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
        std::vector<float> prm = sim.run(1.0f, 0.001f, 2.0f, 25, false, false, true);

        std::cout << "y = " << (prm[0] - 0.5f) * 1000.0f << " + (" << (prm[1] - 0.5f) * 1000.0f << " * x) + " << " (" << (prm[2] - 0.5f) * 1000.0f << " * x^2) + " << " (" << (prm[3] - 0.5f) * 1000.0f << " * x^3)" << std::endl;



    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl;
    }
    return 0;
}
```

output after 1.6 seconds:

```
lower energy found: 38.7319
reheating. num reheats left=23
reheating. num reheats left=22
lower energy found: 35.5697
reheating. num reheats left=21
reheating. num reheats left=20
lower energy found: 28.4186
reheating. num reheats left=19
reheating. num reheats left=18
reheating. num reheats left=17
reheating. num reheats left=16
lower energy found: 28.3671
reheating. num reheats left=15
reheating. num reheats left=14
reheating. num reheats left=13
reheating. num reheats left=12
reheating. num reheats left=11
reheating. num reheats left=10
reheating. num reheats left=9
reheating. num reheats left=8
reheating. num reheats left=7
reheating. num reheats left=6
reheating. num reheats left=5
reheating. num reheats left=4
reheating. num reheats left=3
reheating. num reheats left=2
reheating. num reheats left=1
total computation-time=1.64907 seconds (this includes debugging console-output that is slow)
---------------
OpenCL device info:
NVIDIA GeForce RTX 4070 computed 61% of total work
NVIDIA GeForce RTX 4060 Ti computed 39% of total work
---------------
y = 0.132322 + (1.92231 * x) +  (-2.0096 * x^2) +  (0.973403 * x^3)
```

---

## How To Fit 106 Circles(Radius=0.5) Into a Square(Width=10)

```C++
#include"UfSaCL.h"
#include<vector>
#include<iostream>

int main()
{
    try
    {

        // fit 106 circles into 1 square
        // r=0.5, d=10.0
        // 212 parameters: x,y data for 106 circles
        UFSACL::UltraFastSimulatedAnnealing<106*2, 10000> sim(R"(
                parallelFor(106,
                    {
                        const int id = loopId;
                        // select a circle
                        const float x = parameters[id*2] * 10.0f; // scaling the normalized parameter to the problem dimensions
                        const float y = parameters[id*2+1] * 10.0f; // scaling the normalized parameter to the problem dimensions

                        // brute-force checking collisions with other circles
                        for(int i=0;i<106;i++)
                        {
                            if(i == id) continue;
                            const float x2 = parameters[i*2] * 10.0f;
                            const float y2 = parameters[i*2+1] * 10.0f;
                            const float dx = x-x2;
                            const float dy = y-y2;
                            // no need for sqrt since its just comparison
                            const float r2 = dx*dx + dy*dy;
                            if(r2<1.0f)
                            {
                                energy += 1.0f / (r2+0.00001f); // with smoothing to counter division-by-zero
                            }
                        }

                        // checking collisions with square borders
                        if(x<0.5f)
                            energy += (x-0.5f)*(x-0.5f)*100.0f;

                        if(y<0.5f)
                            energy += (y-0.5f)*(y-0.5f)*100.0f;

                        if(x>9.5f)
                            energy += (x-9.5f)*(x-9.5f)*100.0f;

                        if(y>9.5f)
                            energy += (y-9.5f)*(y-9.5f)*100.0f;
                    });
                
        )");


        sim.build();
        float startTemperature = 1.0f; 
        float stopTemperature = 0.00001f; 
        float coolingRate = 1.05f;
        int numReHeating = 50; 
        std::vector<float> prm = sim.run(startTemperature, stopTemperature, coolingRate, numReHeating, false, false, true);

        for (int i = 0; i < 106; i++)
        {
            std::cout << "circle-" << i << ": x=" << prm[i * 2]*10.0f << " y=" << prm[i * 2 + 1]*10.0f << std::endl;
        }

    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl;
    }
    return 0;
}
```

output after 37 seconds:

```
circle-0: x=4.74646 y=7.63054
circle-1: x=8.08599 y=2.76891
circle-2: x=4.59543 y=6.97461
circle-3: x=2.35543 y=5.07473
circle-4: x=3.54684 y=7.69871
circle-5: x=5.12458 y=4.31354
circle-6: x=8.68024 y=3.57329
circle-7: x=4.01715 y=1.05636
circle-8: x=9.56265 y=7.00547
circle-9: x=7.35706 y=1.59452
circle-10: x=2.60299 y=4.06351
circle-11: x=6.58356 y=8.66685
circle-12: x=7.4059 y=2.28342
circle-13: x=9.52258 y=5.22075
circle-14: x=4.03335 y=0.411437
circle-15: x=4.32967 y=4.39017
circle-16: x=2.06279 y=0.756058
circle-17: x=4.00656 y=8.79961
circle-18: x=1.61906 y=5.83165
circle-19: x=3.25931 y=9.46455
circle-20: x=8.75803 y=0.422126
circle-21: x=2.41347 y=6.30654
circle-22: x=0.573314 y=0.462096
circle-23: x=6.70688 y=1.20252
circle-24: x=6.47936 y=6.81524
circle-25: x=0.419386 y=2.7545
circle-26: x=3.03477 y=0.48132
circle-27: x=8.21741 y=4.30274
circle-28: x=7.74729 y=0.451211
circle-29: x=6.98266 y=4.93609
circle-30: x=6.46547 y=9.41489
circle-31: x=5.51006 y=6.56935
circle-32: x=7.45248 y=9.57558
circle-33: x=9.47234 y=4.60277
circle-34: x=3.60125 y=4.69839
circle-35: x=1.07846 y=2.26814
circle-36: x=3.90699 y=6.60236
circle-37: x=9.37665 y=4.01094
circle-38: x=3.8231 y=3.52756
circle-39: x=6.58991 y=2.24606
circle-40: x=9.4908 y=1.1629
circle-41: x=1.16072 y=1.27144
circle-42: x=8.3665 y=1.68579
circle-43: x=5.57316 y=0.668123
circle-44: x=7.74804 y=7.2897
circle-45: x=7.00378 y=7.33384
circle-46: x=6.31094 y=0.590073
circle-47: x=9.54854 y=2.00119
circle-48: x=4.71637 y=1.77152
circle-49: x=5.69073 y=3.85124
circle-50: x=4.76184 y=5.3462
circle-51: x=9.60991 y=9.56564
circle-52: x=5.85374 y=7.98307
circle-53: x=2.55971 y=9.51443
circle-54: x=4.69668 y=5.97974
circle-55: x=1.16983 y=3.41545
circle-56: x=3.46114 y=1.56515
circle-57: x=8.57105 y=7.39846
circle-58: x=6.41298 y=6.02193
circle-59: x=5.61833 y=5.34915
circle-60: x=2.06975 y=2.72438
circle-61: x=6.32756 y=3.03129
circle-62: x=5.79057 y=1.64428
circle-63: x=7.34837 y=3.06461
circle-64: x=8.43079 y=1.03366
circle-65: x=7.39734 y=6.28122
circle-66: x=5.37316 y=2.5533
circle-67: x=1.58018 y=8.37856
circle-68: x=5.71607 y=9.57986
circle-69: x=4.29986 y=2.82102
circle-70: x=4.53174 y=9.52036
circle-71: x=5.07184 y=8.61891
circle-72: x=5.57517 y=8.95912
circle-73: x=4.88919 y=0.444622
circle-74: x=0.464541 y=5.991
circle-75: x=9.2386 y=7.78033
circle-76: x=1.16317 y=7.43891
circle-77: x=9.51356 y=3.02021
circle-78: x=0.809417 y=9.19217
circle-79: x=4.95062 y=3.09439
circle-80: x=2.88935 y=8.45241
circle-81: x=3.68531 y=2.35217
circle-82: x=1.58049 y=6.87119
circle-83: x=2.25967 y=7.63956
circle-84: x=3.29204 y=5.79831
circle-85: x=0.797132 y=5.43676
circle-86: x=0.511924 y=6.68001
circle-87: x=8.6103 y=9.53746
circle-88: x=8.11822 y=6.35198
circle-89: x=8.48535 y=5.26624
circle-90: x=2.46171 y=1.97315
circle-91: x=7.99127 y=9.33831
circle-92: x=9.53364 y=8.76217
circle-93: x=2.95088 y=6.89564
circle-94: x=7.86005 y=8.31935
circle-95: x=8.89751 y=2.18447
circle-96: x=7.2092 y=8.5563
circle-97: x=0.49783 y=8.18548
circle-98: x=2.97458 y=3.21177
circle-99: x=8.56353 y=8.51816
circle-100: x=4.21296 y=8.10662
circle-101: x=7.20799 y=3.85356
circle-102: x=6.24344 y=4.90556
circle-103: x=9.53271 y=0.432687
circle-104: x=1.18944 y=4.51681
circle-105: x=9.09173 y=6.12325
```
![result](https://i.snipboard.io/hGYIrS.jpg)

output for 200k objects/clones, numReHeating = 15, coolingRate=1.01, after 10 minutes:

![result2](https://i.snipboard.io/GZuPan.jpg)

---

## Neural-network Training

- learns square-root of values between 0.0 and 1.0
- 13 parameters
- 250000 input-output training pairs (simple scalar x,sqrt(x))
- 5000 simulated annealing operations in parallel
- 6 seconds to train

```C++
#include"UfSaCL.h"
#include<vector>
#include<iostream>

int main()
{
    try
    {

        // train a neural-network to compute square-root of x
        // single layer with 8 neurons + 1 output combining neuron with simple summation
        // 16 (1 bias + 1 multiplier before tanh per neuron) + 8 (multipliers of output's input) + 1 (bias of output)
        UFSACL::UltraFastSimulatedAnnealing<16 + 8 + 1, 5000> sim(R"(
     
                const int nData = numTrainingData[0];
                double energyLocal = 0.0f;

                // do same work for each pair of input-output & compute error (as energy for simulated annealing)
                // this parallel for loop is not per workitem but works on all workitems at once, so any local variables (energyLocal) only visible by themselves
                parallelFor(nData,
                {
                        int i=loopId;

                        float output = 0.0f;
                     
                        for(int neuronId=0;neuronId<8;neuronId++)
                        {
                            
                            // neuron bias
                            const float bias = parameters[neuronId*2]*2 - 1;

                            // neuron input multiplier
                            const float mult = parameters[neuronId*2+1]*2 - 1;

                            // neuron output multiplier (actually input of the last neuron on output)
                            const float multOut = parameters[16+neuronId]*2 - 1;

                            float result = tanh(mult * trainingInput[i] + bias) * multOut;  

                            output += result;
                        }

                        // bias of output
                        float result = tanh(output + parameters[16+8]*2 - 1);

                        // how much error did it have against training data?                            
                        float diff = result - trainingOutput[i]; 
                        energyLocal += pow(fabs(diff),0.1f);
                        
                });

                energy += energyLocal;
                
        )");

        const int nTrainingData =250000;
        std::vector<float> trainingDataInput(nTrainingData);
        std::vector<float> trainingDataOutput(nTrainingData);
        std::vector<int> numTrainingData = { nTrainingData };
        for (int i = 0; i < nTrainingData; i++)
        {
            trainingDataInput[i] = i / (double)nTrainingData;
            trainingDataOutput[i] = std::sqrt((double)trainingDataInput[i]);
        }
        sim.addUserInput("trainingInput", trainingDataInput);
        sim.addUserInput("trainingOutput", trainingDataOutput);
        sim.addUserInput("numTrainingData", numTrainingData);
        sim.build();
        float startTemperature = 1.0f;
        float stopTemperature = 0.001f;
        float coolingRate = 1.5f;
        bool debugPerformance = false;
        bool debugDevice = false;
        bool debugEnergy = true;
        int numReHeating = 3;
        std::vector<float> prm = sim.run(
            startTemperature, stopTemperature, coolingRate, numReHeating,
            debugPerformance, debugDevice, debugEnergy,
            [](float* optimizedParameters) {
                // callback that is called whenever a better(lower) energy is found
                // do something with the optimized parameters
                float inp = 0.5f;
                float out = 0.0f;
                for (int i = 0; i < 8; i++)
                {
                    const float bias = optimizedParameters[i * 2] * 2 - 1;

                    // neuron input multiplier
                    const float mult = optimizedParameters[i * 2 + 1] * 2 - 1;

                    // neuron output multiplier (actually input of the last neuron on output)
                    const float multOut = optimizedParameters[16 + i] * 2 - 1;

                    out += std::tanh(mult * inp + bias) * multOut;
                }
                std::cout << "sqrt(0.5f)=" << std::tanh(out + (optimizedParameters[16 + 8] * 2 - 1)) << std::endl;
                std::cout << "------" << std::endl;
            }
        );

        for (float inp = 0.1515; inp < 0.9595; inp += 0.1)
        {
         
            float out = 0.0f;
            for (int i = 0; i < 8; i++)
            {
                const float bias = prm[i * 2]*2 - 1;

                // neuron input multiplier
                const float mult = prm[i * 2 + 1] * 2 - 1;

                // neuron output multiplier (actually input of the last neuron on output)
                const float multOut = prm[16 + i] * 2 - 1;

                out += std::tanh(mult * inp + bias) * multOut;
            }
            std::cout << "sqrt("<<inp<<")=" << std::tanh(out + (prm[16 + 8] * 2 - 1))<<"  error = "<<(std::tanh(out + (prm[16 + 8] * 2 - 1)) - std::sqrt(inp))/std::sqrt(inp) * 100<<"%" << std::endl;
        }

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
...
lower energy found: 149512
sqrt(0.5f)=0.70707
------
lower energy found: 149509
sqrt(0.5f)=0.707077
------
total computation-time=6.12976 seconds (this includes debugging console-output that is slow)
---------------
OpenCL device info:
NVIDIA GeForce RTX 4070 computed 56.9% of total work
NVIDIA GeForce RTX 4060 Ti computed 43.1% of total work
---------------
sqrt(0.1515)=0.404975  error = 4.04509%
sqrt(0.2515)=0.503513  error = 0.401831%
sqrt(0.3515)=0.592673  error = -0.0338904%
sqrt(0.4515)=0.67213  error = 0.0286253%
sqrt(0.5515)=0.741573  error = -0.142368%
sqrt(0.6515)=0.800799  error = -0.787582%
sqrt(0.7515)=0.84987  error = -1.96343%
sqrt(0.8515)=0.889257  error = -3.63158%
sqrt(0.9515)=0.919855  error = -5.6993%
```

