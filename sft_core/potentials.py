import numpy as np

def V_SFT(rho, theta, alpha=1.0):
    """
    Canonical SFT Potential:
    V_SFT(rho, theta) = (alpha/2)*rho^2 + (alpha/2)*rho^4 - alpha*rho^3*cos(3*theta)
    """
    return (alpha / 2) * rho**2 + (alpha / 2) * rho**4 - alpha * rho**3 * np.cos(3 * theta)
