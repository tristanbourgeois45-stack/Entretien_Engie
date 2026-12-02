import matplotlib.pyplot as plt
import seaborn as sbs
import pandas as pd

df = pd.read_csv("temperature.csv",parse_dates= ["date"])
df = df.rename(column = {"temperature_moyenne" : "tp_m"})
df["annee"] = df["date"].dt.year
df["mois"] = df["date"].dt.month
df["HDD"] = (18 - df["tp_m"]).clip(lower = 0)
df["CDD"] = (df["tp_m"] - 18).clip(lower = 0)

plt.plot(df["annee"],df["tp_m"])
plt.title("Températures journalières entre 1991 et 2025")
plt.show()
## attention, rien ne s'affiche si on oublie le plt.plot()

fig, ax = pt.subplots(figsize = (10,4))
ax.plot(df["annee"],df["tp_m"])
ax.fill_between(df["annee"],1999,2010)
ax.set_title("Températures journalières entre 1991 et 2025")
fig.savefig("nappe_températures.png",dpi = 200,bbox_inches = "tight")
plt.show()

## Méthodes les plus classiques : ax.plot() => courbe, ax.scatter() => nuage de points, ax.hist() => histogramme, ax.bar => barchart
