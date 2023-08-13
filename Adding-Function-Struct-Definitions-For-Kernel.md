```C++
 constexpr int N=1024;
 UFSACL::UltraFastSimulatedAnnealing<P1, P2> sim(R"(
               float fx,fy;
               for(int i=0;i<nParticles;i++)
                   calcForce(1+i,1,2,2,&fx,&fy);  
               ...            
        )");

        sim.addFunctionDefinition(std::string("#define nParticles ")+std::to_string(N));
        sim.addFunctionDefinition(R"(
            inline void calcForce(
                const float x1, 
                const float y1,
                const float x2,
                const float y2,
                float * fx,
                float * fy)
            {
                const float dx = x1-x2;
                const float dy = y1-y2;
                const float r = rsqrt(dx*dx + dy*dy + 0.00001f);
                const float r3 = r*r*r;
                *fx = dx * r3;
                *fy = dy * r3;
            }
        )");
        sim.build();
```