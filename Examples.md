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
        UFSACL::UltraFastSimulatedAnnealing<106 * 2, 50000> sim(R"(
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
                                energy += (1.0f - r2)*(1.0f - r2);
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
        float coolingRate = 1.5f;
        int numReHeating = 3;
        std::vector<float> prm = sim.run(startTemperature, stopTemperature, coolingRate, numReHeating, false, false, true);

        for (int i = 0; i < 106; i++)
        {
            std::cout <<"(x-" << prm[i * 2] * 10.0f << ")^2 +  (y-" << prm[i * 2 + 1] * 10.0f<<")^2 = 0.25" << std::endl;
        }

    }
    catch (std::exception& ex)
    {
        std::cout << ex.what() << std::endl;
    }
    return 0;
}
```

output after 203 seconds (copy-paste output to desmos.com to see them):

```
(x-1.99103)^2 +  (y-8.63395)^2 = 0.25
(x-4.95026)^2 +  (y-4.0832)^2 = 0.25
(x-7.45704)^2 +  (y-9.50154)^2 = 0.25
(x-9.49024)^2 +  (y-8.50097)^2 = 0.25
(x-5.4714)^2 +  (y-9.50013)^2 = 0.25
(x-2.4886)^2 +  (y-9.50006)^2 = 0.25
(x-5.87185)^2 +  (y-2.29121)^2 = 0.25
(x-7.44534)^2 +  (y-6.68063)^2 = 0.25
(x-3.9597)^2 +  (y-4.07945)^2 = 0.25
(x-8.39564)^2 +  (y-6.98072)^2 = 0.25
(x-3.4428)^2 +  (y-1.41541)^2 = 0.25
(x-2.48031)^2 +  (y-6.7654)^2 = 0.25
(x-7.78363)^2 +  (y-5.51994)^2 = 0.25
(x-7.95954)^2 +  (y-8.65903)^2 = 0.25
(x-8.62679)^2 +  (y-7.9456)^2 = 0.25
(x-9.50055)^2 +  (y-2.52484)^2 = 0.25
(x-1.49365)^2 +  (y-7.76915)^2 = 0.25
(x-1.84971)^2 +  (y-0.499763)^2 = 0.25
(x-2.48909)^2 +  (y-7.7651)^2 = 0.25
(x-4.47371)^2 +  (y-4.95983)^2 = 0.25
(x-8.50016)^2 +  (y-9.49997)^2 = 0.25
(x-5.83297)^2 +  (y-0.499848)^2 = 0.25
(x-0.498622)^2 +  (y-3.23278)^2 = 0.25
(x-0.851736)^2 +  (y-0.499581)^2 = 0.25
(x-5.97059)^2 +  (y-8.63347)^2 = 0.25
(x-0.499084)^2 +  (y-6.77854)^2 = 0.25
(x-1.47736)^2 +  (y-1.42475)^2 = 0.25
(x-9.50019)^2 +  (y-0.499942)^2 = 0.25
(x-4.45936)^2 +  (y-3.214)^2 = 0.25
(x-6.46453)^2 +  (y-9.50022)^2 = 0.25
(x-1.48591)^2 +  (y-3.22306)^2 = 0.25
(x-8.63977)^2 +  (y-6.01781)^2 = 0.25
(x-4.46429)^2 +  (y-6.77062)^2 = 0.25
(x-5.4581)^2 +  (y-6.76801)^2 = 0.25
(x-4.88441)^2 +  (y-2.31077)^2 = 0.25
(x-2.45911)^2 +  (y-1.41927)^2 = 0.25
(x-4.47725)^2 +  (y-9.50014)^2 = 0.25
(x-5.93855)^2 +  (y-4.06835)^2 = 0.25
(x-8.64381)^2 +  (y-3.02977)^2 = 0.25
(x-3.89499)^2 +  (y-2.30647)^2 = 0.25
(x-5.47738)^2 +  (y-7.76596)^2 = 0.25
(x-0.914549)^2 +  (y-5.87486)^2 = 0.25
(x-9.50083)^2 +  (y-5.5175)^2 = 0.25
(x-3.48289)^2 +  (y-9.50003)^2 = 0.25
(x-9.50053)^2 +  (y-6.5116)^2 = 0.25
(x-2.48346)^2 +  (y-4.95374)^2 = 0.25
(x-6.92426)^2 +  (y-4.04118)^2 = 0.25
(x-1.49011)^2 +  (y-4.96231)^2 = 0.25
(x-0.498052)^2 +  (y-1.42908)^2 = 0.25
(x-4.83775)^2 +  (y-0.51154)^2 = 0.25
(x-0.499448)^2 +  (y-9.50024)^2 = 0.25
(x-9.50105)^2 +  (y-3.52445)^2 = 0.25
(x-3.84241)^2 +  (y-0.499973)^2 = 0.25
(x-1.91227)^2 +  (y-2.32173)^2 = 0.25
(x-2.90311)^2 +  (y-5.86008)^2 = 0.25
(x-9.49991)^2 +  (y-9.50009)^2 = 0.25
(x-8.63965)^2 +  (y-4.02432)^2 = 0.25
(x-4.42748)^2 +  (y-1.42278)^2 = 0.25
(x-7.68024)^2 +  (y-1.50244)^2 = 0.25
(x-9.50124)^2 +  (y-7.50203)^2 = 0.25
(x-7.79483)^2 +  (y-2.53184)^2 = 0.25
(x-3.47816)^2 +  (y-4.95485)^2 = 0.25
(x-6.85723)^2 +  (y-2.26214)^2 = 0.25
(x-1.49394)^2 +  (y-9.50026)^2 = 0.25
(x-1.90989)^2 +  (y-5.86706)^2 = 0.25
(x-2.98588)^2 +  (y-8.63268)^2 = 0.25
(x-4.48055)^2 +  (y-7.76789)^2 = 0.25
(x-6.86306)^2 +  (y-5.86929)^2 = 0.25
(x-9.50136)^2 +  (y-1.52673)^2 = 0.25
(x-7.81539)^2 +  (y-0.499435)^2 = 0.25
(x-3.48451)^2 +  (y-7.76596)^2 = 0.25
(x-5.41309)^2 +  (y-1.40507)^2 = 0.25
(x-0.981726)^2 +  (y-4.1017)^2 = 0.25
(x-0.917275)^2 +  (y-2.33095)^2 = 0.25
(x-2.90476)^2 +  (y-2.31188)^2 = 0.25
(x-5.87605)^2 +  (y-5.86196)^2 = 0.25
(x-0.498925)^2 +  (y-4.97124)^2 = 0.25
(x-1.97654)^2 +  (y-4.09134)^2 = 0.25
(x-6.45275)^2 +  (y-6.77574)^2 = 0.25
(x-7.77665)^2 +  (y-3.52712)^2 = 0.25
(x-2.84665)^2 +  (y-0.499835)^2 = 0.25
(x-3.9808)^2 +  (y-8.63321)^2 = 0.25
(x-8.65082)^2 +  (y-1.02281)^2 = 0.25
(x-1.48918)^2 +  (y-6.77141)^2 = 0.25
(x-5.47159)^2 +  (y-4.94984)^2 = 0.25
(x-7.47502)^2 +  (y-7.76919)^2 = 0.25
(x-4.97587)^2 +  (y-8.63385)^2 = 0.25
(x-4.88689)^2 +  (y-5.86758)^2 = 0.25
(x-2.96874)^2 +  (y-4.08097)^2 = 0.25
(x-6.47145)^2 +  (y-4.9494)^2 = 0.25
(x-2.47579)^2 +  (y-3.21294)^2 = 0.25
(x-6.82718)^2 +  (y-0.498989)^2 = 0.25
(x-7.78232)^2 +  (y-4.52666)^2 = 0.25
(x-0.499328)^2 +  (y-7.7737)^2 = 0.25
(x-8.64067)^2 +  (y-2.01975)^2 = 0.25
(x-3.46741)^2 +  (y-3.20963)^2 = 0.25
(x-8.64239)^2 +  (y-5.02097)^2 = 0.25
(x-0.994899)^2 +  (y-8.63591)^2 = 0.25
(x-6.47509)^2 +  (y-7.7705)^2 = 0.25
(x-6.40053)^2 +  (y-1.38811)^2 = 0.25
(x-3.47199)^2 +  (y-6.76695)^2 = 0.25
(x-9.50084)^2 +  (y-4.52098)^2 = 0.25
(x-5.45249)^2 +  (y-3.19689)^2 = 0.25
(x-6.44744)^2 +  (y-3.16836)^2 = 0.25
(x-6.96552)^2 +  (y-8.63568)^2 = 0.25
(x-3.89569)^2 +  (y-5.86229)^2 = 0.25
```
![result](https://i.snipboard.io/zSK52s.jpg)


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

------------------

## Optimized (more thread-parallelism per block) Version Of Circle Packing:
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
        UFSACL::UltraFastSimulatedAnnealing<106 * 2, 5000> sim(R"(
        const int nIter = ((106 * 106) / WorkGroupThreads) + 1;
        for (int i = 0; i < nIter; i++)
        {
            const int loopId = threadId + WorkGroupThreads * i;
            float cacheX = 0.0f;
            float cacheY = 0.0f;
            int lastIndex = -1;
            if (loopId < 106 * 106)
            {
                int first = loopId % 106;
                int second = loopId / 106;
                // Caching one of circles to decrease memory accesses.
                if(lastIndex != second) {
                    lastIndex = second;
                    cacheX = parameters[second*2] * 10.0f;
                    cacheY = parameters[second*2 + 1] * 10.0f;
                } 
                // select a circle
                const float x = parameters[first*2] * 10.0f; // scaling the normalized parameter to the problem dimensions
                const float y = parameters[first*2+1] * 10.0f; // scaling the normalized parameter to the problem dimensions
                const float x2 = cacheX;
                const float y2 = cacheY;
                // brute-force checking collisions with other circles

                const float dx = x-x2;
                const float dy = y-y2;
                // no need for sqrt since its just comparison
                const float r2 = dx*dx + dy*dy;
                if(r2<1.0f)
                {
                    energy += (1.0f - r2)*(1.0f - r2);
                }
            }
        }


        const int nIter2 = ((106) / WorkGroupThreads) + 1;
        for (int i = 0; i < nIter2; i++)
        {
            const int loopId = threadId + WorkGroupThreads * i;
            if (loopId < 106)
            {
                const float x = parameters[loopId*2] * 10.0f; // scaling the normalized parameter to the problem dimensions
                const float y = parameters[loopId*2+1] * 10.0f; // scaling the normalized parameter to the problem dimensions
                // checking collisions with square borders
                if(x<0.5f)
                    energy += (x-0.5f)*(x-0.5f)*100.0f;

                if(y<0.5f)
                    energy += (y-0.5f)*(y-0.5f)*100.0f;

                if(x>9.5f)
                    energy += (x-9.5f)*(x-9.5f)*100.0f;

                if(y>9.5f)
                    energy += (y-9.5f)*(y-9.5f)*100.0f;
            }
        }
        )");
 

        sim.build();
        float startTemperature = 1.0f;
        float stopTemperature = 0.00001f;
        float coolingRate = 1.5f;
        int numReHeating = 50;
        std::vector<float> prm = sim.run(startTemperature, stopTemperature, coolingRate, numReHeating, false, false, true);

        for (int i = 0; i < 106; i++)
        {
            std::cout << "(x-" << prm[i * 2] * 10.0f << ")^2 +  (y-" << prm[i * 2 + 1] * 10.0f << ")^2 = 0.25" << std::endl;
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
lower energy found: 106.413
total computation-time=23.5624 seconds (this includes debugging console-output that is slow)
---------------
OpenCL device info:
NVIDIA GeForce RTX 4070 computed 22.22% of total work
NVIDIA GeForce RTX 5070 computed 66.88% of total work
AMD Ryzen 9 7900 12-Core Processor computed 10.9% of total work
---------------
(x-6.16801)^2 +  (y-5.13397)^2 = 0.25
(x-8.5299)^2 +  (y-0.495314)^2 = 0.25
(x-1.35418)^2 +  (y-4.6784)^2 = 0.25
(x-3.8334)^2 +  (y-9.5015)^2 = 0.25
(x-8.64008)^2 +  (y-9.02999)^2 = 0.25
(x-5.79973)^2 +  (y-7.789)^2 = 0.25
(x-5.82636)^2 +  (y-4.19561)^2 = 0.25
(x-8.17741)^2 +  (y-5.23519)^2 = 0.25
(x-0.499599)^2 +  (y-0.745468)^2 = 0.25
(x-6.78803)^2 +  (y-7.80582)^2 = 0.25
(x-3.87667)^2 +  (y-4.19143)^2 = 0.25
(x-1.46318)^2 +  (y-0.499027)^2 = 0.25
(x-9.50075)^2 +  (y-5.56955)^2 = 0.25
(x-0.498364)^2 +  (y-8.12557)^2 = 0.25
(x-7.11087)^2 +  (y-6.8835)^2 = 0.25
(x-4.84939)^2 +  (y-4.18866)^2 = 0.25
(x-6.79764)^2 +  (y-9.50078)^2 = 0.25
(x-8.6437)^2 +  (y-8.04749)^2 = 0.25
(x-2.15857)^2 +  (y-1.20546)^2 = 0.25
(x-5.33425)^2 +  (y-1.35482)^2 = 0.25
(x-1.34187)^2 +  (y-2.67605)^2 = 0.25
(x-4.81275)^2 +  (y-7.77812)^2 = 0.25
(x-0.497904)^2 +  (y-6.15531)^2 = 0.25
(x-2.84425)^2 +  (y-9.5011)^2 = 0.25
(x-4.08643)^2 +  (y-5.16114)^2 = 0.25
(x-2.8421)^2 +  (y-0.498934)^2 = 0.25
(x-1.34798)^2 +  (y-3.68448)^2 = 0.25
(x-4.87348)^2 +  (y-3.20133)^2 = 0.25
(x-0.498759)^2 +  (y-7.14562)^2 = 0.25
(x-9.5007)^2 +  (y-3.59007)^2 = 0.25
(x-0.502891)^2 +  (y-9.49963)^2 = 0.25
(x-3.29294)^2 +  (y-1.38686)^2 = 0.25
(x-7.67223)^2 +  (y-6.08794)^2 = 0.25
(x-3.34377)^2 +  (y-5.83014)^2 = 0.25
(x-7.7813)^2 +  (y-9.50092)^2 = 0.25
(x-8.52569)^2 +  (y-1.44786)^2 = 0.25
(x-4.81802)^2 +  (y-9.50112)^2 = 0.25
(x-5.30877)^2 +  (y-8.6423)^2 = 0.25
(x-9.50098)^2 +  (y-1.59919)^2 = 0.25
(x-5.80617)^2 +  (y-9.50159)^2 = 0.25
(x-0.498252)^2 +  (y-4.17729)^2 = 0.25
(x-9.5017)^2 +  (y-0.601277)^2 = 0.25
(x-1.2096)^2 +  (y-8.78415)^2 = 0.25
(x-6.81677)^2 +  (y-3.37852)^2 = 0.25
(x-2.3993)^2 +  (y-6.15526)^2 = 0.25
(x-5.64198)^2 +  (y-5.99027)^2 = 0.25
(x-6.80011)^2 +  (y-2.39059)^2 = 0.25
(x-6.63146)^2 +  (y-6.01797)^2 = 0.25
(x-3.83236)^2 +  (y-0.499464)^2 = 0.25
(x-2.19456)^2 +  (y-2.18706)^2 = 0.25
(x-4.13066)^2 +  (y-6.82555)^2 = 0.25
(x-4.64675)^2 +  (y-5.97449)^2 = 0.25
(x-4.32252)^2 +  (y-8.63832)^2 = 0.25
(x-8.6548)^2 +  (y-6.0822)^2 = 0.25
(x-5.1681)^2 +  (y-5.12357)^2 = 0.25
(x-3.89312)^2 +  (y-3.19531)^2 = 0.25
(x-7.67207)^2 +  (y-3.89428)^2 = 0.25
(x-2.84338)^2 +  (y-7.81523)^2 = 0.25
(x-2.18133)^2 +  (y-7.12244)^2 = 0.25
(x-1.34472)^2 +  (y-6.64873)^2 = 0.25
(x-7.75862)^2 +  (y-7.62902)^2 = 0.25
(x-9.5011)^2 +  (y-9.50247)^2 = 0.25
(x-1.45342)^2 +  (y-7.81407)^2 = 0.25
(x-2.2044)^2 +  (y-4.18869)^2 = 0.25
(x-6.7915)^2 +  (y-4.35187)^2 = 0.25
(x-3.82627)^2 +  (y-7.77422)^2 = 0.25
(x-1.19777)^2 +  (y-1.4594)^2 = 0.25
(x-2.18073)^2 +  (y-8.55715)^2 = 0.25
(x-6.79353)^2 +  (y-0.498883)^2 = 0.25
(x-3.13439)^2 +  (y-6.83061)^2 = 0.25
(x-3.03334)^2 +  (y-2.69844)^2 = 0.25
(x-7.66247)^2 +  (y-0.942203)^2 = 0.25
(x-7.66161)^2 +  (y-1.92022)^2 = 0.25
(x-9.50084)^2 +  (y-2.59534)^2 = 0.25
(x-5.12842)^2 +  (y-6.84199)^2 = 0.25
(x-9.50166)^2 +  (y-4.58235)^2 = 0.25
(x-9.50036)^2 +  (y-7.5428)^2 = 0.25
(x-5.8537)^2 +  (y-3.20085)^2 = 0.25
(x-3.86404)^2 +  (y-2.20293)^2 = 0.25
(x-0.49858)^2 +  (y-2.1616)^2 = 0.25
(x-2.21509)^2 +  (y-5.18083)^2 = 0.25
(x-0.498766)^2 +  (y-5.16897)^2 = 0.25
(x-6.12053)^2 +  (y-6.86147)^2 = 0.25
(x-6.47606)^2 +  (y-1.44485)^2 = 0.25
(x-8.57982)^2 +  (y-7.06369)^2 = 0.25
(x-4.34055)^2 +  (y-1.35172)^2 = 0.25
(x-5.83332)^2 +  (y-2.20898)^2 = 0.25
(x-5.8147)^2 +  (y-0.498721)^2 = 0.25
(x-7.42556)^2 +  (y-8.57117)^2 = 0.25
(x-0.498179)^2 +  (y-3.18012)^2 = 0.25
(x-9.50175)^2 +  (y-6.56288)^2 = 0.25
(x-3.03954)^2 +  (y-3.68731)^2 = 0.25
(x-7.66937)^2 +  (y-2.90115)^2 = 0.25
(x-3.33834)^2 +  (y-8.64904)^2 = 0.25
(x-8.53283)^2 +  (y-3.3817)^2 = 0.25
(x-2.18763)^2 +  (y-3.18697)^2 = 0.25
(x-6.2997)^2 +  (y-8.64968)^2 = 0.25
(x-1.86286)^2 +  (y-9.50195)^2 = 0.25
(x-3.14181)^2 +  (y-4.85144)^2 = 0.25
(x-1.35928)^2 +  (y-5.66678)^2 = 0.25
(x-4.8459)^2 +  (y-2.21345)^2 = 0.25
(x-8.5294)^2 +  (y-2.41159)^2 = 0.25
(x-8.55376)^2 +  (y-4.34725)^2 = 0.25
(x-4.82699)^2 +  (y-0.498429)^2 = 0.25
(x-9.50142)^2 +  (y-8.5264)^2 = 0.25
(x-7.19927)^2 +  (y-5.22387)^2 = 0.25
```
