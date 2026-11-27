from abc import ABC, abstractmethod

class WeatherDerivative(ABC):
    def __init__(self,strike,tick,cap):
        self.strike = strike
        self.tick = tick
        self.cap = cap

    @abstractmethod
    def payoff(self,index):
        pass

class HDDCall(WeatherDerivative):
    # on gagne pour le Call si index > strike
    def payoff(self,index):
        return min(self.tick * max(index - self.strike , 0),self.cap)


class HDDPut(WeatherDerivative):
    # on gagne pour le Put si index < strike
    def payoff(self,index):
        return min(self.tick * max(self.strike - index , 0),self.cap)

class HDDSwap(WeatherDerivative):
    # On gagne si index > strike, on perd si index < strike
    def payoff(self, index):
        pay = self.tick * (index - self.strike)
        if pay > self.cap:
            return self.cap
        elif pay < -self.cap:
            return -self.cap
        else:
            return pay
