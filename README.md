    🖋️ EMNIST-Handwriting-Recognition

Bu layihə, əlyazma simvollarını (rəqəmlər və hərflər) tanımaq üçün hazırlanmış Deep Learning əsaslı bir veb tətbiqidir. EMNIST (Extended MNIST) dataseti üzərində öyrədilmiş CNN modeli vasitəsilə işləyir.

<p align="center">
  <img src="assets/model_structure.jfif" width="800" title="CNN Architecture">
</p>

    🚀 Xüsusiyyətlər
Real-time Drawing: Brauzerdə birbaşa canvas üzərində yazı yazmaq imkanı.

Deep Learning Backend: TensorFlow/Keras ilə qurulmuş yüksək dəqiqlikli CNN modeli.

FastAPI Integration: Sürətli və effektiv asinxron API xidməti.

Top-3 Predictions: Modelin yalnız ən yaxşı nəticəsini deyil, hər birinin ehtimal faizini göstərən vizual bar-lar.

Preprocessing: Şəkillərin avtomatik ölçüləndirilməsi, rəng invertasiyası və normalizasiyası.

    🛠️ Texnologiya Steki
Model: TensorFlow, Keras, NumPy

Backend: FastAPI, Uvicorn, 

Frontend: HTML5 Canvas, CSS3 (Modern UI), JavaScript (Fetch API)

    🏗️ Model Memarlığı
Model EMNIST Balanced dataseti (47 sinif) üzərində qurulub. Memarlıq aşağıdakı kimidir:

Data Augmentation: Təlim zamanı rotasiya və zoom tətbiq olunub.

Conv2D Təbəqələri: Xüsusiyyətlərin çıxarılması üçün Batch Normalization ilə gücləndirilmiş konvolusiya qatları.

Dense Təbəqələri: Dropout (0.4) təbəqələri ilə overfitting-in qarşısı alınıb.

Optimizer: Adam optimizer və dinamik ReduceLROnPlateau öyrənmə dərəcəsi.

    💻 Quraşdırma və Başlatma
1. Repozitoriyanı klonlayın:

git clone https://github.com/samadsafarov/EMNIST-Handwriting-Recognition.git

2. Lazım olan kitabxanaları yükləyin:

pip install fastapi uvicorn tensorflow numpy 

3. Modeli hazırlayın (və ya mövcud olanı istifadə edin):
Əgər .keras faylınız yoxdursa, model təlimi kodunu işə salın:

python train_model.py

4. Serveri başladın:

uvicorn main:app --reload


Daha sonra brauzerdə http://127.0.0.1:8000 ünvanına daxil olun.

    📁 Qovluq Strukturu

.
├── main.py             
├── train_model.py      
├── emnist_model_v2.keras

├── static/
│└── index.html      
└── README.md         


📝 QeydModelin giriş ölçüsü 28 x 28 pikseldir. Şəkil göndərilərkən backend tərəfində avtomatik olaraq boz miqyasına (grayscale) çevrilir və rəngləri tərs çevrilərək (bitwise not) modelin başa düşəcəyi formata salınır.