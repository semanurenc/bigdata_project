from pyspark.sql import SparkSession
import folium

# 1) Spark oturumu oluştur
spark = SparkSession.builder.appName("house-project").getOrCreate()

# 2) CSV dosyasını Spark ile oku
# house_data.csv dosyasının yolu:
df_spark = spark.read.csv(
    r"C:\Users\sema\Downloads\house_data.csv",
    header=True,
    inferSchema=True
)

print("Spark DataFrame ilk 5 satır:")
df_spark.show(5)

# 3) Spark DataFrame -> Pandas DataFrame
house_pd = df_spark.toPandas()

print("\nPandas DataFrame ilk 5 satır:")
print(house_pd.head())

print("\nSütun isimleri:")
print(list(house_pd.columns))

print("\nVeri tipleri:")
print(house_pd.dtypes)

# --- HARİTA OLUŞTURMA ---

# Sadece ihtiyacımız olan kolonları alalım
df_map = house_pd[["lat", "long", "price"]].dropna().copy()

# Çok fazla nokta olmasın diye 500 tane örnek alalım (rastgele)
if len(df_map) > 500:
    df_map = df_map.sample(n=500, random_state=42)

# Haritanın merkezini ortalama koordinata göre ayarla
center_lat = df_map["lat"].mean()
center_long = df_map["long"].mean()

# Harita objesi
m = folium.Map(location=[center_lat, center_long], zoom_start=10)

# Her ev için küçük bir nokta çizelim
for _, row in df_map.iterrows():
    folium.CircleMarker(
        location=[row["lat"], row["long"]],
        radius=3,
        popup=f"Price: {row['price']}",
        fill=True,
        fill_opacity=0.6,
    ).add_to(m)

# Haritayı HTML dosyası olarak kaydet
m.save("house_price_map.html")
print("\nHarita kaydedildi: house_price_map.html")

# Spark oturumunu kapatalım (opsiyonel ama iyi alışkanlık)
spark.stop()
import matplotlib.pyplot as plt
import seaborn as sns

# --- KORELASYON ANALİZİ ---

# Sadece sayısal sütunları seç
numeric_df = house_pd.select_dtypes(include=["int32", "int64", "float64"])

# Fiyat ile korelasyonları al
corr_price = numeric_df.corr()["price"].sort_values(ascending=False)

print("\nFiyata göre korelasyon sıralaması:")
print(corr_price)

# --- KORELASYON GRAFİĞİ ---
plt.figure(figsize=(8, 10))
sns.barplot(x=corr_price.values, y=corr_price.index)
plt.title("Fiyat ile Değişken Korelasyonları")
plt.xlabel("Korelasyon Katsayısı")
plt.ylabel("Değişken")
plt.tight_layout()
plt.savefig("korelasyon_grafik.png")


print("\nKorelasyon grafiği kaydedildi: korelasyon_grafik.png")
# --- PARAMETRE - FİYAT İLİŞKİSİ GRAFİKLERİ ---

import matplotlib.pyplot as plt

# 1) sqft_living - price
plt.figure(figsize=(8,6))
plt.scatter(house_pd["sqft_living"], house_pd["price"], alpha=0.3)
plt.xlabel("sqft_living (m2)")
plt.ylabel("Fiyat")
plt.title("Yaşam Alanı (sqft_living) - Fiyat İlişkisi")
plt.grid(True)


# 2) grade - price
plt.figure(figsize=(8,6))
plt.scatter(house_pd["grade"], house_pd["price"], alpha=0.3, color="orange")
plt.xlabel("grade (Kalite Skoru)")
plt.ylabel("Fiyat")
plt.title("Kalite Skoru (grade) - Fiyat İlişkisi")
plt.grid(True)


# 3) bathrooms - price
plt.figure(figsize=(8,6))
plt.scatter(house_pd["bathrooms"], house_pd["price"], alpha=0.3, color="green")
plt.xlabel("Banyo Sayısı")
plt.ylabel("Fiyat")
plt.title("Banyo Sayısı - Fiyat İlişkisi")
plt.grid(True)
# --- GRADIENT BOOSTING REGRESSION ---

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Kullanılacak özellik sütunları
features = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above",
    "sqft_basement", "yr_built", "yr_renovated", "lat", "long",
    "sqft_living15", "sqft_lot15"
]

X = house_pd[features]
y = house_pd["price"]

# Eğitim-test bölme
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Gradient Boosting modeli
model = GradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)

# Tahmin
y_pred = model.predict(X_test)

# Performans
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nGradient Boosting Sonuçları:")
print("MSE:", mse)
print("R2 Skoru:", r2)

# --- Feature Importance Grafiği ---
import numpy as np
import matplotlib.pyplot as plt

importance = model.feature_importances_
sorted_idx = np.argsort(importance)

plt.figure(figsize=(10, 8))
plt.barh(np.array(features)[sorted_idx], importance[sorted_idx])
plt.xlabel("Özellik Önemi")
plt.title("Gradient Boosting Feature Importance")
plt.show()
