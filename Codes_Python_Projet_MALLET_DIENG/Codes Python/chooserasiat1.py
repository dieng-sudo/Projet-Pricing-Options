
"""

On veut déterminer le prix d'un chooser asiatique dans le modèle de Black-Scholes 
par la méthode de Monte-Carlo.


Paramètres principaux :
    S0    : prix initial
    K     : strike
    r     : taux sans risque
    sigma : volatilité
    T     : maturité (en années)
    m : nombre de pas de temps 
    N : nombre de trajectoires simulées
    tau : temps de choix pour le chooser


"""


import numpy as np
import matplotlib.pyplot as plt 
from time import time


def chooser_asia(S0,T,K,r,sigma,m,N) :
   
    """
    Estime le prix d'un chooser asiatique  par Monte-Carlo.

    Retourne un tableau à 11 colonnes et 3 lignes
    La colonne i correspond à tau = i * T /10 et les lignes 
    donnent successivement
    prix : estimation du prix 
    valeur basse de l'intervalle de confiance au niveau 95 %
    valeur haute de l'intervalle de confiance au niveau 95%

    Notes d'implémentation :
    - On simule S_{t} selon :
        S_{t+dt} = S_t * exp( (r - q - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z )
      avec Z ~ N(0,1) i.i.d.
    
    """
    t0 = time()

    drift = (r  - 0.5 * sigma**2) *  T / m
    vol_sqrt_dt = sigma * np.sqrt(T/m)
    
    #initialise le tableau qui va stocker les payoffs pour les differents tau
    payoffs=np.zeros((N,11))
    
    for i in range(N):
    
        # generation de l'alea gaussien pour les trajectoires
        Z = np.random.normal(0,1,m)
        #initialisation du tableau de valeurs de la trajectoire
        S = np.zeros(m+1)
        #initialisation de la trajectoire
        S[0]= S0
        # generation de la trajectoire par recurrence
        for j in range(m):
            S[j+1] = S[j] *  np.exp( drift + vol_sqrt_dt * Z[j])
        
        # boucle d'indice pour les 11 valeurs de tau possibles de 0 à 10
        for tau_index in range(11): 
            # valeur de tau correspondant à l'indice
            tau = tau_index * T /10 
            # indice de trajectoire correspondant à tau
            m_tau = int(np.floor(tau_index * m /10))
            # valeur de l'integrale de tajectoire jusque tau
            if tau_index == 0:
                int_S_tau = 0
            else:
                int_S_tau = np.sum(S[: m_tau]) / m_tau
            # calcul de la moyenne de S jusqu'à T
            S_avg = np.sum(S) / m
            if tau_index < 10:
                # calcul du critere de décision call vs put
                crit= K * T - int_S_tau
                crit *= r /  ( np.exp(r * (T-tau) ) -1 )

                # calcul du payoff selon call ou put
                if S[m_tau] >= crit:
                    newpayoff= np.exp(-r * T) * np.max([S_avg - K, 0])
                else:
                    newpayoff= np.exp(-r * T) * np.max([K - S_avg , 0])
            else :
                newpayoff = np.abs(S_avg - K)
            
            # affectation du payoff dans son tableau
            payoffs[i,tau_index] = newpayoff
        
    # initialisation de tableau de resultat à 12 colonnes
    result = np.zeros( (3, 12) )
    # reboucle d'indice pour les 11 valeurs de tau possibles
    for tau_index in range(11):
        price = float(np.mean(payoffs[:,tau_index]))
        # ddof=1 pour un estimateur sans biais de la variance
        se = float(np.std(payoffs[:,tau_index], ddof=1) / np.sqrt(N))
        ci95_low = price - 1.96 * se
        ci95_high =  price + 1.96 * se
        result[0,tau_index]= price
        result[1,tau_index]= ci95_low 
        result[2,tau_index]= ci95_high
   
    
    t1 = time()
    # le temps de calcul est mis dans la colonne 11
    result[0,11] = t1-t0
   
    return result


# ------------------ Exemple d'utilisation ------------------

S0 = 100.0   # Spot
K = 100.0    # Strike
r = 0.02     # 2 % en continu
sigma = 0.25 # 25 % de vol
T = 1.0      # 1 an
m = 52       #  hebdomadaire 
N = 40000


choos = chooser_asia( S0, T,K, r, sigma, m, N)


print("temps de calcul", choos[0,11])

    
    
plt.plot(np.arange(11),choos[0,:11], color = 'b')
plt.plot(np.arange(11),choos[1,:11], label = "Intervalle de confiance à 95%", color = 'r')
plt.plot(np.arange(11),choos[2,:11], color = 'r')
plt.title("Prix du chooser asiatique")
plt.xlabel("Tau (en dizaine de % de T)")
plt.ylabel("Prix")
plt.legend()
plt.show()
