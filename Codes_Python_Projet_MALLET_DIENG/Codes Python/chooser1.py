
"""



 Dans le modèle de Black-Scholes :
    C = S * N(d1) - K * exp(-r*T) * N(d2)
avec
    d1 = [ln(S/K) + (r + 0.5 * sigma^2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

où :
    S     = prix spot de l'actif sous-jacent
    K     = prix d'exercice
    r     = taux sans risque 
    T     = maturité (en années)
    sigma = volatilité implicite
    N(.)  = fonction de répartition de la loi normale centrée réduite

"""

from math import log, sqrt, exp, erf
import matplotlib.pyplot as plt 


def norm_cdf(x):
    
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black_scholes_call(S, T, K,  r, sigma):
    

    # Cas limite : maturité immédiate -> valeur intrinsèque
    if T == 0.0:
        return max(S - K, 0.0)

   

    # Calcul des d1 et d2 (formule standard)
    sqrtT = sqrt(T)
    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    # Prix du call
    call_price = S * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2)
    return call_price

def black_scholes_put(S, T, K,  r, sigma):
    
    # pour avoir la valeur du put on utilise la formule de parite call-put
    
    result = black_scholes_call(S, T, K,  r, sigma)
    result += K * exp(-r * T) - S
    
    return result 

def chooser(S, T, tau, K, r, sigma) :
    
    # la formule de pricing du chooser comprend deux termes cf rapport
    
    term1 = black_scholes_call(S, T, K,  r, sigma)
    term2 = black_scholes_put(S, tau, K* exp(-r*(T-tau)),  r, sigma)
    
    return term1 +term2
    



# Paramètres d'exemple :
S = 100.0     # spot
K = 100.0     # strike
T = 1.0       # 1 an
r = 0.02      # 2% en continu
sigma = 0.25  # 25%


list_tau = []
list_chooser = []

for i in range(53) :
    
    curr_tau = i / 52
    list_tau.append(curr_tau)
    list_chooser.append(chooser(S, T, curr_tau, K, r, sigma))

plt.plot(list_tau,list_chooser)
plt.title("Le prix du chooser croit avec tau")
plt.xlabel("tau")
plt.ylabel("chooser")
plt.show()
    
