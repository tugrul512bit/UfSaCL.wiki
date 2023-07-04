Users can easily harness the power of 256 GPU threads per object(or per lower-energy candidate) in kernel code string:

```C++
parallelFor(N,{ int i = loopId; /* do something with i */ });
```

this is equivalent to a conditional execution on all threads of workgroup:

```C++                              
{
    const int numLoopIter = (ITERS / WorkGroupThreads) + 1;     
        for(int iGPGPU=0;iGPGPU<numLoopIter;iGPGPU++)                          
        {                                                       
            const int loopId = threadId + WorkGroupThreads * iGPGPU; 
            if(loopId < ITERS)                                  
            {                                                   
                // code block
            } 
        }
}
```

There is also another version with barrier for synchronizing workgroup threads:

```C++
parallelForWithBarrier(N,{ int i = loopId; /* do something with i */ });
```

this is equal to following code:

```C++
{
    const int numLoopIter = (ITERS / WorkGroupThreads) + 1;     
        for(int iGPGPU=0;iGPGPU<numLoopIter;iGPGPU++)                          
        {                                                       
            const int loopId = threadId + WorkGroupThreads * iGPGPU; 
            if(loopId < ITERS)                                  
            {                                                   
                // code block
            } 
            barrier(CLK_LOCAL_MEM_FENCE);
        }
}

```

[neural network](https://github.com/tugrul512bit/UfSaCL/wiki/Examples#neural-network-training) uses parallelFor to compute 8 neurons at once.