import pandas as pd

class GettingRealDataSet:
    def __init__(self):
        pass
        
    def main(self):
        WEATHER_RATE = GettingWeatherRate()
        WEATHER_RATE.function()

        LUNAR_ILLUMINATION = GettingLunarIllumination()
        LUNAR_ILLUMINATION.function()

        STRATEGIC_VALUE = GettingStrategicValue()
        STRATEGIC_VALUE.function()
        return 

class GettingWeatherRate: # Миша далает
    def __init__(self):
        pass
    def function(self):
        return

class GettingLunarIllumination: # Егор далает
    def __init__(self):
        pass
    def function(self):
        return

class GettingStrategicValue: # Тайя далает
    def __init__(self):
        pass
    def function(self):
        return


if __name__ == "__main__":
    data_set = GettingRealDataSet()
    result = data_set.main()