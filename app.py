import streamlit as st
import pandas as pd
import pyreadstat
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import numpy as np

# Sayfa Yapılandırması
st.set_page_config(page_title="TGSS 2024 Analiz Laboratuvarı", layout="wide")

@st.cache_data
def veri_hazirla():
    # SPSS dosyasını ve meta verileri oku
    df, meta = pyreadstat.read_sav('TGSS2024.sav')
    return df, meta.column_names_to_labels, meta.variable_measure, meta.variable_value_labels

try:
    df, rehber, tipler, deger_anlamlari = veri_hazirla()
    st.title("🔬 TGSS 2024: Akıllı Analiz Laboratuvarı")
    st.markdown("---")

    # --- BÖLÜM 1: DEĞİŞKEN SEÇİMİ VE KİMLİK ---
    st.sidebar.header("🔍 Ana Soru Seçimi")
    secilen_etiket = st.sidebar.selectbox("Analiz edilecek ana soruyu seçin:", list(rehber.values()))
    kod = [k for k, v in rehber.items() if v == secilen_etiket][0]
    olcum = tipler.get(kod, "Bilinmiyor")

    # Künye Metrikleri
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ölçüm Seviyesi", olcum.capitalize())
    c2.metric("Veri Formatı", str(df[kod].dtype))
    c3.metric("Örneklem (N)", f"{df[kod].count()} Kişi")
    
    if olcum == 'scale' or df[kod].dtype in ['float64', 'int64']:
        c4.metric("Genel Ortalama", f"{df[kod].mean():.2f}")

    # İstatistik Tablosu ve Dağılım Grafiği
    col_t, col_g = st.columns([1, 2])
    with col_t:
        st.subheader("📊 Betimleyici Özet")
        if olcum == 'scale':
            st.dataframe(df[kod].describe().to_frame().T.style.format("{:.2f}"))
        else:
            anlamlar = deger_anlamlari.get(kod, {})
            counts = df[kod].value_counts().sort_index()
            freq_df = pd.DataFrame({
                'Cevap': [anlamlar.get(x, f"Kod {x}") for x in counts.index],
                'Yüzde (%)': (df[kod].value_counts(normalize=True).sort_index().values * 100).round(2)
            })
            st.table(freq_df)

    with col_g:
        plot_df = df[[kod]].copy().dropna()
        if kod in deger_anlamlari: 
            plot_df[kod] = plot_df[kod].map(deger_anlamlari[kod])
        st.plotly_chart(px.histogram(plot_df, x=kod, title="Cevap Dağılımı", 
                                     template="plotly_white", color_discrete_sequence=['#636EFA']), use_container_width=True)

    # --- BÖLÜM 2: YAPAY ZEKA TAHMİNİ ---
    st.divider()
    st.header("🤖 Yapay Zeka Tahmin Motoru")
    
    if 'tahminciler' not in st.session_state:
        st.session_state['tahminciler'] = []

    if st.button("En Güçlü 5 Belirleyici Faktörü Bul"):
        with st.spinner("Yapay zeka örüntüleri tarıyor..."):
            target_df = df[df[kod].notna()]
            X_ham = target_df.select_dtypes(include=[np.number]).drop(columns=[kod])
            X = X_ham.loc[:, X_ham.isnull().mean() < 0.4].fillna(X_ham.median())
            y = target_df[kod]
            
            model = RandomForestRegressor(n_estimators=50) if olcum == 'scale' else RandomForestClassifier(n_estimators=50)
            model.fit(X, y)
            
            # BURASI: İlk 5 faktöre odaklandık
            importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
            st.session_state['tahminciler'] = importances.index.tolist()
            
            st.subheader("🔥 En Güçlü 5 Etken")
            for i, (k, v) in enumerate(importances.items()):
                st.write(f"🔹 **{rehber.get(k, k)}** (Bağlantı Gücü: %{v*100:.1f})")

    # --- BÖLÜM 3: DERİN BAKIŞ (ESNEK KARŞILAŞTIRMA) ---
    st.divider()
    st.header("🔗 İlişki Analizi ve Uzman Yorumu")
    
    ai_onerileri = st.session_state['tahminciler']
    tum_liste = list(rehber.keys())
    
    # AI önerileri listenin başında, diğerleri devamında
    secenekler = ai_onerileri + [x for x in tum_liste if x not in ai_onerileri]
    
    predictor_kod = st.selectbox(
        "Karşılaştırmak istediğiniz etkeni seçin (Yapay zeka önerileri ⭐ ile işaretlenmiştir):", 
        secenekler,
        format_func=lambda x: f"⭐ AI: {rehber.get(x, x)}" if x in ai_onerileri else rehber.get(x, x)
    )

    if predictor_kod:
        # Analitik Yorum
        corr_val = df[[kod, predictor_kod]].corr().iloc[0, 1]
        yon = "pozitif (beraber artıyor)" if corr_val > 0.1 else "negatif (ters orantılı)" if corr_val < -0.1 else "karmaşık/zayıf"
        st.success(f"**Uzman Yorumu:** '{rehber.get(predictor_kod)}' ile bu soru arasında **{yon}** bir ilişki var.")

        # Görselleştirme
        if olcum != 'scale':
            avg_df = df.groupby(kod)[predictor_kod].mean().reset_index()
            avg_df['Grup'] = avg_df[kod].map(deger_anlamlari.get(kod, {}))
            fig = px.bar(avg_df, x='Grup', y=predictor_kod, text_auto='.2f', 
                         color=predictor_kod, color_continuous_scale='Blues', template="plotly_white",
                         title=f"Gruplara Göre Ortalama {rehber.get(predictor_kod)}")
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 Sütun yüksekliği, o cevabı verenlerin ortalamasını gösterir.")
        else:
            fig = px.scatter(df.sample(min(800, len(df))), x=predictor_kod, y=kod, 
                            trendline="ols", template="plotly_white", title="Doğrusal Eğilim")
            st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"Sistemsel Hata: {e}")