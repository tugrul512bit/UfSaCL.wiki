Simulated annealing kernel allows use of in-chip local memory that is fast. Some code from [neural network that learns square-root function](https://github.com/tugrul512bit/UfSaCL/wiki/Examples#neural-network-training): 

```C++
        UFSACL::UltraFastSimulatedAnnealing<16+8+1, 10000> sim(R"(
                local float neuronResults[8];   
                ...
        )");
```