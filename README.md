import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 url = https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
df = pd.read_csv(url, sep=";")           # or pd.read_csv("winequality-red.csv", sep=";")
print(df.head())
print("\nQuality counts:\n", df["quality"].value_counts().sort_index())
df["quality"].value_counts().sort_index().plot(kind="bar", color="darkred")
plt.title("Distribution of Wine Quality")
plt.xlabel("Quality"); plt.ylabel("Count")
plt.show()
print("\nSkewness of quality :", df["quality"].skew())
print("Kurtosis of quality :", df["quality"].kurt())
print("Skewness of alcohol :", df["alcohol"].skew())
df["alcohol_log"] = np.log(df["alcohol"])
print("Skewness of log(alcohol):", df["alcohol_log"].skew())
 fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(df["alcohol"], bins=20);     ax[0].set_title("Alcohol (original)")
ax[1].hist(df["alcohol_log"], bins=20); ax[1].set_title("Alcohol (log transformed)")
plt.show()

2. import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
 iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)   
y = iris.target                                           
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Total samples   :", len(X))
print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))
print("\nFirst 5 training rows:\n", X_train.head())

3. import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
 iris = load_iris()
X, y = iris.data, iris.target
 X_scaled = StandardScaler().fit_transform(X)       
pca = PCA(n_components=2)                          
X_pca = pca.fit_transform(X_scaled)
 print("Original shape:", X.shape, " Reduced shape:", X_pca.shape)
print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Total variance retained :", pca.explained_variance_ratio_.sum())
 for i, name in enumerate(iris.target_names):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=name)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Iris Dataset (2D)")
plt.legend()
plt.show()

4. 0&1
import pandas as pd 
form sklearn.datasets import load_iris 
form sklearn.preprocessing import MinMaxScaler
iris=load_iris()
df=pd.dataframe(iris.data, colums=iris.features_names)
print ("original data ",df.head())
Scaler=MinMaxScaler()
Scaled_data=Scaler.fit_transform(df)
new_df=pd.dataframe(Scaled_data,colunms=iris.feature_names)
print("Scaled data:")
print(new_df.head().round(2))
print("minimum value :")
print(new_df.min())
print("maximum value:")
print("new_df.max())
5 .tsne
import pandas as pd 
from sklearn.datasets import load_iris
from sklearn.monifod import TSNE
iris = load_iris()
x,y = iris.data,iris.target
tsne=TSNE(n=component , perplexity=30,random_state=42)
x_tsne=tsne.fit_transfrom(x)
print("original shape",x.shape,"after tsne:",x.shape)
for i name in enumerate(iris,target_names):
    plt.scatter(x_tsne[y==i,0],x_tsne[y==i,1] label=name)
plt.title ("tsne iris dataset")
plt.xlabel("tsne 1")
plt.ylabel("tsne 2")
plt.legend()
plt.show()
6.titanic
import pandas as pd
pd.read_csv("titanic.csv")
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nInfo:",df.info())
print("\nMissing values:\n", df.isnull().sum())
print("\nBasic statistics:\n", df.describe())
 df["Age"] = df["Age"].fillna(df["Age"].median())
print("\nMissing Age values after imputation:", df["Age"].isnull().sum())
7. b0 &b1
import numpy as np
import matplotlib.pyplot as plt
x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13])
y = np.array([1, 3, 2, 5, 7, 8, 8, 9, 10, 12, 16, 18])
n = len(x)
mean_x = np.mean(x)
mean_y = np.mean(y)
SS_xy = np.sum(x*y) - n*mean_x*mean_y
SS_xx = np.sum(x*x) - n*mean_x*mean_x  
b1 = SS_xy / SS_xx
b0 = mean_y - b1*mean_x
print("Intercept (b0):", round(b0, 4))
print("Slope (b1):", round(b1, 4))
print("Polyfit:", np.polyfit(x, y, 1))
y_pred = b0 + b1*x
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x, y_pred, color="green", label="Regression Line")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()
8. 
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
weather = ['Sunny','Sunny','Overcast','Rainy','Rainy','Rainy',
           'Overcast','Sunny','Sunny','Rainy','Sunny','Overcast',
           'Overcast','Rainy']
temp = ['Hot','Hot','Hot','Mild','Cool','Cool','Cool','Mild',
        'Cool','Mild','Mild','Mild','Hot','Mild']
play = ['No','No','Yes','Yes','Yes','No','Yes','No',
        'Yes','Yes','Yes','Yes','Yes','No']
le = LabelEncoder()
w = le.fit_transform(weather)
t = le.fit_transform(temp)
p = le.fit_transform(play)
X = list(zip(w, t))
model = CategoricalNB()
model.fit(X, p)
prediction = model.predict([[0, 2]])
print("Predicted class:", prediction[0])
print("Play the sport?:", le.inverse_transform(prediction)[0])
print("Probabilities:", model.predict_proba([[0, 2]]).round(3))


