#pragma once

struct PidController
{
public:
    float value;
    float target;
    float proportionalGain;
    float derivativeGain;
    float integralGain;
    float prevError;
    float sumError;

    float Update(float newValue, float timestep)
    {
        float error = target - newValue;
        float slope = (error - prevError) / timestep;
        
        sumError += error * timestep;
        prevError = error;

        value =
            proportionalGain * error +
            derivativeGain * slope +
            integralGain * sumError;

        return value;
    }
};
