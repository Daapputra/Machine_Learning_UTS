import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def main():
    # 1. Memuat Data
    print("Memuat dataset 'citrus.csv'...")
    try:
        df = pd.read_csv('citrus.csv')
    except FileNotFoundError:
        print("Error: File 'citrus.csv' tidak ditemukan. Pastikan file berada di direktori yang sama.")
        return

    # 2. Pra-pemrosesan Data
    print("Melakukan pra-pemrosesan data...")
    
    # Mengubah label teks ('orange' dan 'grapefruit') menjadi bentuk numerik
    le = LabelEncoder()
    df['name'] = le.fit_transform(df['name'])
    
    # Memisahkan data menjadi atribut (X) dan label (y)
    X = df.drop('name', axis=1)
    y = df['name']
    
    # Membagi data menjadi data latih dan data uji (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Melakukan standarisasi (Scaling) karena terdapat perbedaan skala pada fitur (misal berat vs RGB)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Mendapatkan nama asli dari kelas untuk keperluan report
    target_names = [str(cls) for cls in le.classes_]

    # 3 & 4. Pembangunan dan Pelatihan Model
    print("\nMelatih model-model machine learning...")
    
    # Inisialisasi model
    dt_model = DecisionTreeClassifier(random_state=42)
    nb_model = GaussianNB()
    svm_model = SVC(random_state=42)
    
    # Pelatihan model (Training)
    dt_model.fit(X_train_scaled, y_train)
    nb_model.fit(X_train_scaled, y_train)
    svm_model.fit(X_train_scaled, y_train)
    
    # 5. Evaluasi dan Perbandingan Model
    print("\n===============================")
    print("--- HASIL EVALUASI MODEL ---")
    print("===============================\n")
    
    models = {
        "1. Decision Tree": dt_model,
        "2. Naive Bayes": nb_model,
        "3. Support Vector Machine (SVM)": svm_model
    }
    
    for model_name, model in models.items():
        # Memprediksi hasil menggunakan data uji
        y_pred = model.predict(X_test_scaled)
        
        # Mengukur akurasi
        acc = accuracy_score(y_test, y_pred)
        
        print(f"{model_name}")
        print("-" * len(model_name))
        print(f"Akurasi: {acc * 100:.2f}%\n")
        print("Laporan Detail:")
        print(classification_report(y_test, y_pred, target_names=target_names))
        print("=" * 40 + "\n")
        
if __name__ == "__main__":
    main()
