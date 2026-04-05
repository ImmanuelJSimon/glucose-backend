# Diab_Sim.py

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

class GlucoseModel_diabetes:
    def __init__(self):
        self.S_G = 0.045713040977716446
        self.p_2 = 0.15807342529296875
        self.p_3 = 1.892294494609814e-05
        
        self.I_b = 0.0   # ✅ No basal insulin (T1D)
        self.n = 0.031275913119316
        self.a = 0.09160809963941574
        self.G_b = 80.0

        self.k = 0.017708992585539818
        self.f = 0.0025515963789075613

        self.t_meal = 60

    def set_meal(self, A):
        self.A = A
    def set_Gb(self, Gb):
        self.G_b = Gb

    def meal_input(self, t):
        t_shift = t - self.t_meal
        if t_shift < 0:
            return 0.0
        return self.A * t_shift * np.exp(-self.k * t_shift)

    def insulin_input(self, t):
        if 60 <= t <= 65:
            return 20
        return 0

    def glucose_insulin_model(self, t, y):
        G, I, X = y

        u_meal = self.meal_input(t)
        u_insulin = self.insulin_input(t)   # 👈 NEW

        dGdt = -self.S_G * (G - self.G_b) - X * G + self.f * u_meal

        dIdt = -self.n * I + u_insulin   # 👈 ADD INPUT HERE

        dXdt = -self.p_2 * X + self.p_3 * I

        return [dGdt, dIdt, dXdt]

    def simulate(self, total_time):
        ic = [self.G_b, 0.0, 0.0]  # ✅ Start with no insulin

        t_eval = np.arange(0, total_time + 1, 1)

        solution = solve_ivp(
            self.glucose_insulin_model,
            (0, total_time),
            ic,
            t_eval=t_eval
        )

        return solution.t, solution.y
    
if __name__ == '__main__':
    model = GlucoseModel_diabetes()

    t, sol = model.simulate(300)

    G = sol[0]
    I = sol[1]
    X = sol[2]

    plt.figure(figsize=(10,6))
    plt.plot(t, G, label="Glucose")
    plt.plot(t, I, label="Insulin")
    plt.axvline(60, linestyle="--", label="Meal Time")

    plt.legend()
    plt.grid()
    plt.title("Diabetes Glucose-Insulin Model with Bolus")
    plt.show()