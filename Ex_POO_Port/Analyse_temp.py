import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 48.85,
    "longitude": 2.35,
    "start_date": "1991-01-01",
    "end_date": "2025-11-30",
    "daily": "temperature_2m_mean",
    "timezone": "Europe/Paris",
}

try :
    reponse = requests.get(url,params,timeout = 10)
    reponse.raise_for_status()

except requests.RequestException as e:
    print(f"Erreur lors de l'appel de l'API {e}")
    raise SystemExit

data = reponse.json()

df = pd.DataFrame({"date" : data["daily"]["time"],"temperature_moyenne" : data["daily"]["temperature_2m_mean"]})
df.to_csv("temperature.csv", index = False) # index permet de ne pas afficher les index lors de la construction du dataframe sur pandas
df["date"] = pd.to_datetime(df["date"])
base = 18
df["HDD"] = np.maximum(df["temperature_moyenne"]-base,0)
df["CDD"] = np.minimum(df["temperature_moyenne"]-base,0)

annees = list(range(1991,2025))
hivers = [df[(df["date"] >= f"{annee}-11-01") & (df["date"] <= f"{annee + 1}-03-31")]
    for annee in range(1991, 2025)]
#print (hivers)
HDD_hivers = [hiver["HDD"].sum() for hiver in hivers]
print(HDD_hivers)

for i in range(len(hivers)-1):
    print(f"L'index HDD de l'hiver {annees[i]} - {annees[i+1]} est de {HDD_hivers[i]} ")

moyennes = df.groupby(df["date"].dt.dayofyear)["temperature_moyenne"].mean()
df["Anomalie_quot"] = df["temperature_moyenne"] - df["date"].dt.dayofyear.map(moyennes)
# la méthode map permet de remplacer une valeur par une autre

moyenne_annu = [df.loc[df["date"].dt.year == i, "temperature_moyenne"].mean() for i in annees]
tps_annu_pd = [df.loc[df["date"].dt.year == i, "temperature_moyenne"] for i in annees]
tps_annu = [[x.item() for x in tps_annu_pd[i]] for i in range(len(tps_annu_pd))]
#moyenne_annu = [x.item() for x in moyenne_annu]


""" On va faire une petite regression linéaire permettant de montrer globalement l'évolution de ma température moyenne"""

x_ = sum(annees) / len(annees)
y_ = sum(moyenne_annu) / len(moyenne_annu)

a = sum((x - x_) * (y - y_) for x, y in zip(annees, moyenne_annu)) / sum((x - x_) ** 2 for x in annees)
# zip permet de créer une liste de tuples avec à chaque fois un élément de annees et un de moyenne_annu
b = y_ - a * x_
y_reg = [a*x + b for x in annees]

plt.plot(annees,moyenne_annu)
plt.plot(annees,y_reg,marker = 'o',color = 'r',markersize=3,linewidth=1)
## Markersize permet de faire changer la taille du marker
## linewidth permet de faire varier l'épaisseur de la courbe
plt.xlabel("années")
plt.ylabel("moyennes annuelles de température")
plt.title("évolution de la température moyenne entre 1991 et 2025")
plt.show()

cmap = plt.cm.viridis
for k, (annee, temps) in enumerate(zip(annees, tps_annu)):
    plt.plot(range(1, len(temps) + 1), temps, color=cmap(k / (len(annees) - 1)), linewidth=0.5, alpha=0.6)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(min(annees), max(annees)))
plt.colorbar(sm, ax=plt.gca(), label="Année")
plt.show()

print(df.head())
# print(df.dtypes)
# print(df.isna().sum())
# print(df["date"].duplicated().sum())
# print(df.resample("ME",on = "date")["HDD"].sum())
# print(df.resample("YE",on = "date")["HDD"].sum())
# print(df.resample("ME",on = "date")["CDD"].sum())
# print(df.resample("YE",on = "date")["CDD"].sum())