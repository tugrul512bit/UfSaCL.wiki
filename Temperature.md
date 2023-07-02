Temperature decreases in every iteration by a simple division operation:

```C++
temp /= rate;
```

Temperature of 0.5f means any parameter point can reach any point in its own dimension by randomization. In normalized coordinates, the 0.5f point can reach 1.0f and 0.0f points by randomly adding value between 0 and 0.5f. When normalized value overflows or underflows the 0 or 1, it goes back from opposite side, 1.15f becomes 0.15f and -0.4f becomes 0.4f.

The rate of cooling affects the quality of solution. Some local-minimas can only be jumped out of by big enough temperatures and cooling too fast misses the opportunity. Also very slow cooling increases run-time too much. Adding more state-clones increases the possibility of finding the global minima / jumping out of local minima. When cooling is too fast, increasing number of state-clones can help, with power of high-end GPUs. For simple algorithms, bottleneck is pcie-bandwidth. For dense linear algebra inside state clones, GPU-compute power becomes more important.

By default, number of re-heating is set to 5. Very simple algorithms can work with no re-heating while some complex algorithms require hundreds of times of refining.