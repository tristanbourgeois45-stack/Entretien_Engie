import pandas as pd

data = pd.read_csv("temperature.csv",parse_dates = ["date"])
data["temp_plus_1"] = data["temperature_moyenne"] + 1

# print(data.iloc[2])
# print(data.head())
# print(type(data["date"]))
# print(data[data["temperature_moyenne"] > 13])
# print(data.shape)

data1 = pd.DataFrame({"a":1,"b":2,"c":3,"d":4},index = [0])
data1.to_csv("data1.csv",index = True)
# print(data.dtypes)
# print(data.info())
# print(data.describe())
# print(data["temperature_moyenne"].sum())
# print(data["temperature_moyenne"].value_counts())
# print(data["temperature_moyenne"].head())
#print(data.loc[data["temperature_moyenne"] > 10,"date"]) # donne la date de tous les jours ou la température moyenne ets passée au dessus de 10 degrés
#print(data.at[10,"temperature_moyenne"]) # permet d modifier une valeur unique dans le dataframe
#print(data.loc[data["date"] == "2025-01-15","temperature_moyenne"].item()) # sans le item(), python aurait renvoyé également l'indice
#print(data.assign(temp_F = lambda d: d["temperature_moyenne"] * 5 )) # crée une nouvelle colonne tout encréant en même tmeps un nouveau data_frame
data = data.rename(columns = {"temperature_moyenne" : "tp_m"})
#data["tp_m"] = data["tp_m"].astype(int)
#data["tp_m"] = data["tp_m"].clip(lower = 7)
#data["tp_m"] = data["tp_m"].round(0) ## permet d'arrondir a n-ème chiffre après la virgule
#data["tp_m"] = data["tp_m"].map(lambda x: 2*x) # permet d'appliquer une fonction à l'entièreté d'une colonne
data = data.sort_values("tp_m", ascending = True) ## classe dans l'ordre croissant de svaleurs d ela colonne tp_m
data = data.sort_index() ## classe dans l'ordre croissant des indices
print(data)
















