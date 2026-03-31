
"""

On veut déterminer le prix d'un call asiatique (moyenne arithmétique)
dans le modèle de Black-Scholes par la méthode de Monte-Carlo.


Payoff à l'échéance T :
    Call_asian = max( (1/m)*sum_{i=1..m} S_{iT/m} - K , 0 )



Paramètres principaux :
    S0    : prix spot initial
    K     : strike
    r     : taux sans risque
    sigma : volatilité
    T     : maturité (en années)
    m : nombre de pas de temps
    N : nombre de trajectoires simulées

"""


import numpy as np
import matplotlib.pyplot as plt
from time import time


def asian_call(S0,T,K,r,sigma,m,N) :

    """
    Estime le prix d'un call asiatique (moyenne arithmétique) par Monte-Carlo.

    Retourne :
        price : estimation du prix
        se    : erreur-type de Monte-Carlo
        ci95  : intervalle de confiance 95%

    Notes d'implémentation :
    - On simule S_{t} selon :
        S_{t+dt} = S_t * exp( (r - q - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z )
      avec Z ~ N(0,1) i.i.d.

    """
    t0=time()

    drift = (r  - 0.5 * sigma**2) *  T / m
    vol_sqrt_dt = sigma * np.sqrt(T/m)

    payoffs=[]

    for i in range(N):
        Z = np.random.normal(0,1,m)
        S = np.zeros(m+1)
        S[0]= S0
        for j in range(m):
            S[j+1] = S[j] *  np.exp( drift + vol_sqrt_dt * Z[j])
        # calcul de cours moyen puis du payoff
        S_avg = np.sum(S) / m
        newpayoff= np.exp(-r * T) * np.max([S_avg - K, 0])
        payoffs.append(newpayoff)

    price = float(np.mean(payoffs))
    #ddof=1 pour un estimateur sans biais de la variance
    se = float(np.std(payoffs, ddof=1) / np.sqrt(N))
    ci95_low = price - 1.96 * se
    ci95_high =  price + 1.96 * se
    t1 = time()
    return price, ci95_low, ci95_high, t1-t0



#--- Paramètres -----------------

S0 = 100.0   # Spot
K = 100.0    # Strike
r = 0.02     # 2 % en continu
sigma = 0.25 # 25 % de vol
T = 1.0      # 1 an
m = 252

#-----visualisation de 5 trajectoires du sous-jacent

drift = (r  - 0.5 * sigma**2) *  T / m
vol_sqrt_dt = sigma * np.sqrt(T/m)
for i in range(5) :
    Z = np.random.normal(0,1,m)
    S = np.zeros(m+1)
    S[0]= S0
    for j in range(m):
        S[j+1] = S[j] *  np.exp( drift + vol_sqrt_dt * Z[j])
    plt.plot(np.arange(m+1),S)

plt.ylabel("Prix")
plt.xlabel("Temps")
plt.title("Quelques trajectoires simulées du sous-jacent")
plt.show()


#--- Exemple d'utilisation -----------------

# pour calcul plus rapide
m = 52
# revenir à m=252 pour etre plus précis
N = 10**5

price, ci95_l, ci95_h, dur = asian_call( S0, T,K, r, sigma, m, N)

print()
print("*****************************************")
print()
print("-- Exemple d'utilisation --")
print()
print("N = ", N, " m = ", m)
print("Prix du call asiatique : ", np.round(price, 4))
print("IC 95% : [",np.round(ci95_l,4),",", np.round(ci95_h,4),"]")
print("Temps de calcul : ", np.round(dur,2))
print()
print("*****************************************")
print()




# ---------Etude selon N ----------------------

valeurs = []
conf_l = []
conf_h = []
list_puiss= [2,3,4,5]

t3 = time()

print("-- Evolution avec N --")
print()
for puiss in list_puiss:
    N = 10**puiss
    price, ci95_l,ci95_h, dur = asian_call( S0, T,K, r, sigma, m, N)
    print("Pour N = 10^",puiss," le prix est : ", np.round(price, 4))
    valeurs.append(price)
    conf_l.append(ci95_l)
    conf_h.append(ci95_h)

plt.figure()
plt.plot(list_puiss,valeurs, color = 'b')
plt.plot(list_puiss,conf_l, label = "Intervalle de confiance à 95%", color = 'r')
plt.plot(list_puiss,conf_h, color = 'r')
plt.title("Convergence du prix du call asiatique")
plt.xlabel("Puissance de dix pour N")
plt.legend()
plt.show()

t4 = time()
print()
print("Temps de calcul total : ", np.round(t4 - t3,2))
print()
print("*****************************************")
print()


# ------------Etude selon m ---------------

N = 10**5

valeurs = []
conf_l = []
conf_h = []

list_m= [12, 52, 252]
# dans le rapport on a utilisé
#list_m= [12, 52, 252, 1600]
# mais le calcul peut prendre 10 minutes

t3 = time()

print("-- Evolution avec m --")
print()
for val_m in list_m:
    price, ci95_l,ci95_h, dur = asian_call( S0, T,K, r, sigma, val_m, N)
    print("Pour m =",val_m," le prix est : ", np.round(price, 4))
    valeurs.append(price)
    conf_l.append(ci95_l)
    conf_h.append(ci95_h)

plt.figure()
plt.plot(list_m,valeurs, color = 'b')
plt.title("Dépendance au nombre de pas du prix du call asiatique")
plt.xlabel("Valeur de m")
plt.show()

t4 = time()

print()
print("Temps de calcul total : ", np.round(t4 - t3,2))
print()
print("*****************************************")

