import pandas as pd

df = pd.read_csv("temperature.csv", parse_dates = ["date"])
df = df.rename(columns = {"temperature_moyenne" : "tp_m"})
df["HDD"] = (18 - df["tp_m"]).clip(lower = 0)
df["CDD"] = (df["tp_m"] - 18).clip(lower = 0)

## .dt donne accès à un morceau d'une année sur toute une colonne d'un coup. il ne marche que sur une colonne du type datetime64 => il faut convertir la colonne de dates en datetime64
#print(df.info())

df["annee"] = df["date"].dt.year
df["mois"] = df["date"].dt.month
df["jour_annee"] = df["date"].dt.day_of_year
df["date_fr"] = df["date"].dt.strftime("%d/%m/%Y") # permet de formater la date comme on le veut
df["jour_semaine"] = df["date"].dt.day_name() # disons qu'on cherche à regarder l'évolution de la température ou l'évolution du marché par rapport au jour de la semaine

df["normale"] = df.groupby("jour_annee")["tp_m"].transform("mean")
df["tp_veille"] = df["tp_m"].shift(1) # permet de créer une colonne avec les résultats de la veille
df["Ecart_7_jours"] = df["tp_m"].diff(7) # permet d'avoir l'écarte entre la valeur du jour J et du jours j-n
df["M_7j"] = df["tp_m"].rolling(7).mean() # oermet de calculer une moyenne glissante sur 7 jours des valeurs de temperature moyennes
# les méthodes.cut() et .qcut() permettent de classer selon des bornes deja que l'on choisi arbitrairement ou selon des quartiles
df["classe"] = pd.cut(df["tp_m"],bins = [-20,0,10,20,40], labels = ["caillant","froid","doux","chaud"])
df["classeq"] = pd.qcut(df["tp_m"],q = 4, labels = ["caillant","froid","doux","chaud"])

print(df.groupby("jour_semaine")["HDD"].mean()) # on va donc créer dans un premier temps des colonnes qui permettent de rapprocher certaines qualités des colonnes, et on va ensuite créer des geoupes à partir de ces qualités pour y faire des calculs
print(df.groupby("jour_semaine")["HDD"].transform("mean").head()) # fait la même chose que .mean() mais ne change as la taille du tableau => il y a répétition des valerus mais on peut ainsi créer une nouvelle colonne
print(df.head())