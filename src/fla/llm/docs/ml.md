# Makine öğrenmesi ile anomali tespiti

## ML anomali bulgusu (ML_ANOMALY)
Anomali modeli normal uçuşlardan çıkarılan 2 saniyelik pencerelerle eğitilir ve yeni uçuşta normalden sapan bölgeleri işaretler. Skor 0-1 arasıdır; 0.5 normal uçuşların en uç %1'ine karşılık gelir, varsayılan eşik 0.6'dır. Bulgu, en çok sapan sinyalleri listeler. ML bulguları sağlık skoruna dahil edilmez, kural tabanlı analizin kaçırabileceği durumlar için ek işarettir. Kendi aracınızın normal uçuşlarıyla 'fla ml train' komutuyla eğitilen model yanlış alarmları azaltır.
