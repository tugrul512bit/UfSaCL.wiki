Currently dynamically loading from std::vector is not supported. User must generate the string manually:
```
sim.addFunctionDefinition(R"(
  // Using opencl constant memory space.
  constant int NUM_CIRCLES = 106;
  constant int CONSTANT_ARR[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
)");
```

since it accepts a string to add before kernel string, it can be dynamically generated in run-time (just like kernel's string).