import matplotlib
matplotlib.use("macosx")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px

# df = pd.read_csv("temperature.csv",parse_dates= ["date"])
# df = df.rename(columns = {"temperature_moyenne" : "tp_m"})
# df["annee"] = df["date"].dt.year
# df["mois"] = df["date"].dt.month
# df["HDD"] = (18 - df["tp_m"]).clip(lower = 0)
# df["CDD"] = (df["tp_m"] - 18).clip(lower = 0)
#
# plt.plot(df["annee"],df["tp_m"])
# plt.title("Températures journalières entre 1991 et 2025")
# plt.show()
# ## attention, rien ne s'affiche si on oublie le plt.plot()
#
# fig, ax = plt.subplots(figsize = (10,4))
# ax.plot(df["annee"],df["tp_m"])
# ax.fill_between(df["annee"],10,15,alpha = 0.3,color = 'r')
# ax.axhline(35, alpha = 0.7)
# ax.axvline(2008, alpha = 0.7,color = 'green')
# ax.set_title("Températures journalières entre 1991 et 2025")
# plt.show()
#
# ## Méthodes les plus classiques : ax.plot() => courbe, ax.scatter() => nuage de points, ax.hist() => histogramme, ax.bar => barchart
#
# fig, axes = plt.subplots(2,1, figsize = (10,6),sharex = True) # sharex permet de les aligner selon l'axe x / sinon ca serait sharey = True
# # axes[0].plot(moy.index,moy.values)
# # axes[0].set_title("temperature moyenne anuelle")
#
# hdd_an = df.groupby("annee")["HDD"].sum()
# axes[1].bar(hdd_an.index,hdd_an.values)
# axes[1].set_title("HDD annuels")
#
# fig.suptitle("Paris, 1991 - 2025")
# fig.tight_layout() ## affiche automatiquement l'espacement des graphiques pour n'avoir aucun chevauchements
# fig.savefig("Temp_Paris.png",dpi = 200, bbos_inches = "tight") ## la dernière instruction fait la même chose que tight_layout mais sur la sauvegarde .png
# plt.show()
#
# sns.set_theme(style = "whitegrid") # on peut changer l'affichage de la grille ici
# sns.lineplot(data = df,x = "mois",y = "tp_m")
# plt.show()
#
# long = df.melt(id_vars = "mois",value_vars = ["HDD","CDD"],var_name = "type",value_name = "degres_jours")
# print(long)
# sns.violinplot( data = long, x = "mois", y = "degres_jours", hue = "type")
# plt.show()
# sns.heatmap(df.pivot_table(index = "annee",columns = "mois", values = "HDD", aggfunc = "sum"),cmap = "coolwarm")
# plt.show()
#
# sns.heatmap(df.pivot_table(index = "annee",columns = "mois",values = "tp_m",aggfunc = "mean"),cmap = "coolwarm")
# plt.show()
#
# X_Y_grid = np.meshgrid(df["mois"],df["annee"])
# #print(Z.shape,X_Y_grid.shape)
#
# import plotly.graph_objects as go
#
# tableau = df[df["annee"] < 2025].pivot_table(index="annee", columns="mois", values="tp_m", aggfunc="mean")
#
# fig = go.Figure(go.Surface(z=tableau.values, x=tableau.columns, y=tableau.index, colorscale="RdBu_r"))
# fig.update_layout(title="Température moyenne par mois et par année",
#                   scene=dict(xaxis_title="Mois", yaxis_title="Année", zaxis_title="°C"))
# fig.show()
#
# """     tracé de la nappe 3D de la température mensuelle entre 1991 et 2021     """
#
# df["annee"] = df["date"].dt.year
# df["mois"] = df["date"].dt.month
# df["Jour"] = df["date"].dt.day_of_year
# df["HDD"] = (18 - df["tp_m"]).clip(lower = 0)
# tableau = df[df["annee"] < 2024]
# Z = tableau.pivot_table(index = "annee",column = "Mois",values = "tp_m",aggfunc = "mean")
# # permet de créer un tableau à double entrée avec les trois colonnes d'un tableau à entrée simple
# nouv_tab = Z.melt(id_vars = "annee",value_vars = "")
#
# tableau = df[df["annee"] < 2025]
# Z = tableau.pivot_table(index = "annee", columns = "mois", values = "tp_m",aggfunc = "mean")
# print(Z)
# print(df)
# X,Y = np.meshgrid(Z.columns,Z.index)
# print(X.shape,Y.shape,Z.shape)
#
# fig = plt.figure(figsize = (16,7))
# ax = fig.add_subplot(projection = "3d")
# nappe = ax.plot_surface(X,Y,Z,cmap = "coolwarm")
# ax.set_xlabel("Mois")
# ax.set_ylabel("Années")
# ax.set_zlabel("Température mensuelle moyenne")
# ax.set_title("Température à Paris entre 1991 et 2025")
# fig.tight_layout()
# fig.savefig("nappe_températures.png",dpi = 200,bbox_inches = "tight")
# plt.show()
#
# """  créer des figures python 3D et 2D """
#
# fig = plt.figure(figsize = (10,6))
# ax =  fig.add_subplot(projection = '3d')
# ax.set_xlabel("titrex")
# ax.set_ylabel("titrey")
# ax.set_zlabel("titrez")
# ax.set_title("titre general")
# ax.tight_layout()
# fig.savefig("titre.png",dpi = 200,bbox_inches = "tight")
# plt.show()

sns.get_dataset_names() # une liste de noms de tous les datasets les plus connus, sur lesquels on peut
crash = sns.load_dataset('car_crashes')
iris = sns.load_dataset('iris')
planets = sns.load_dataset('planets')

"""   étude du data set car crashes   """

#print(sns.scatterplot(x = "speeding",y = "total",data = crash,size = "alcohol"))
#print(sns.histplot(crash["speeding"],kde = True,bins = 20))
# print(sns.barplot(x = "total", y = "speeding",data = crash))
# print(sns.jointplot(x = "speeding",y = "total",data = crash,kind = 'reg'))
#print(crash.dtypes)
crash = crash.drop(columns = ["abbrev"])
cov = crash.corr()
print(sns.heatmap(data = cov,annot = True,cmap = 'coolwarm'))
print(sns.clustermap(data = cov,standard_scale=1, cmap="viridis", figsize=(8, 12)))
print(sns.pairplot(crash,kind = 'reg'))
plt.show()

print(crash.head())
# print(iris.head())
# print(planets.head())





























