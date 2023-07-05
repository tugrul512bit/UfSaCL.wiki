Only float and double are supported. Default is float.

```C++
UFSACL::UltraFastSimulatedAnnealing<106*2, 100000,double> simHighPrecision(" energy += 1.0;");
UFSACL::UltraFastSimulatedAnnealing<106*2, 100000> sim(" energy += 1.0f;");
```