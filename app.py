import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# ۱. تنظیمات صفحه در حالت عریض (Wide Dashboard)
st.set_page_config(
    page_title="داشبورد هوشمند تشخیص آریتمی قلبی",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ۲. استایل‌دهی پیشرفته CSS برای رنگ‌بندی مدرن و کارت‌های گرادینت
st.markdown("""
    <style>
    /* پس‌زمینه کلی صفحه */
    .stApp {
        background: linear-gradient(135deg, #f0f4f8 0%, #d9e2ec 100%);
    }
    
    /* بنر اصلی بالای صفحه */
    .hero-banner {
        background: linear-gradient(90deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 25px 30px;
        border-radius: 18px;
        color: white;
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        margin-bottom: 25px;
        text-align: right;
        direction: rtl;
    }
    
    /* کارت‌های شاخص (KPI Cards) */
    .metric-card {
        padding: 18px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 6px 15px rgba(0,0,0,0.1);
        margin-bottom: 15px;
    }
    .card-blue { background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); }
    .card-purple { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .card-teal { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .card-danger { background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%); }
    
    /* باکس فرم ورودی */
    div[data-testid="stForm"] {
        background-color: #ffffff;
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
        border-top: 6px solid #2a5298;
    }
    
    /* دکمه تحلیل گرادینت */
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #ff416c 0%, #ff4b2b 100%);
        color: white !important;
        font-size: 18px !important;
        font-weight: bold !important;
        border-radius: 12px !important;
        height: 55px !important;
        border: none !important;
        box-shadow: 0 5px 15px rgba(255, 75, 43, 0.4) !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(255, 75, 43, 0.6) !important;
    }
    </style>
""", unsafe_allow_html=True)

# دیکشنری نام‌های فارسی و آیکون برای زیبایی فیلدها
FEATURE_LABELS = {
    "qt_interval": ("⏱️ فاصله QT (qt_interval)", "میلی‌ثانیه / ثانیه"),
    "st_elevation": ("📈 ارتفاع قطعه ST (st_elevation)", "میلی‌ولت"),
    "t_wave_inversion": ("〰️ معکوس شدن موج T (t_wave_inversion)", "شاخص موج"),
    "lf_hf_ratio": ("💓 نسبت LF/HF (lf_hf_ratio)", "نسبت فرکانس ضربان"),
    "cholesterol": ("🩸 کلسترول خون (cholesterol)", "mg/dL"),
    "creatinine": ("🧪 کراتینین خون (creatinine)", "mg/dL"),
    "age": ("👤 سن بیمار (age)", "سال"),
    "heart_rate": ("❤️ ضربان قلب (heart_rate)", "ضربان در دقیقه")
}

# ۳. بارگذاری مدل
@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, "arrhythmia_model.joblib")
    if not os.path.exists(file_path):
        file_path = r"C:\Users\Microsoft\Documents\arrhythmia_model.joblib"
    if not os.path.exists(file_path):
        return None, None
    saved_data = joblib.load(file_path)
    return saved_data['model'], saved_data['features']

model, features = load_model()

# ۴. نوار کناری (Sidebar) رنگی و حرفه‌ای
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #1e3c72;'>🫀 پنل کنترلی سامانه</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.success("🟢 **وضعیت مدل:** فعال و آماده تحلیل")
    st.info(
        "**الگوریتم هسته:** درخت تصمیم (Decision Tree)\n\n"
        "**تعداد نشانگرهای حیاتی:** ۶ پارامتر منتخب بالینی\n\n"
        "**خروجی سیستم:** تشخیص هوشمند + ۳ نمودار تحلیلی"
    )
    st.markdown("---")
    st.caption("طراحی شده با Python & Streamlit")

# ۵. بنر هدر اصلی
st.markdown("""
    <div class="hero-banner">
        <h1 style="margin:0; font-size: 32px; color: #ffffff;">🩺 داشبورد هوشمند تحلیل و تشخیص آریتمی قلبی</h1>
        <p style="margin-top:8px; font-size: 16px; color: #cfd8dc;">
            سیستم تصمیم‌یار بالینی مبتنی بر یادگیری ماشین جهت پایش شاخص‌های الکتروکاردیوگرام (ECG) و بیومارکرهای خونی
        </p>
    </div>
""", unsafe_allow_html=True)

if model is None or features is None:
    st.error("❌ فایل مدل (`arrhythmia_model.joblib`) پیدا نشد! ابتدا کد آموزش مدل را در ژوپیتر اجرا کنید.")
    st.stop()

# ۶. کارت‌های اطلاعاتی بالای صفحه (KPIs)
kpi1, kpi2, kpi3 = st.columns(3)
with kpi1:
    st.markdown(f"""
        <div class="metric-card card-blue">
            <h4 style="margin:0; color:#e0e0e0;">تعداد پارامترهای کلیدی</h4>
            <h2 style="margin:5px 0 0 0; color:white;">{len(features)} شاخص بالینی</h2>
        </div>
    """, unsafe_allow_html=True)
with kpi2:
    st.markdown("""
        <div class="metric-card card-purple">
            <h4 style="margin:0; color:#e0e0e0;">موتور پردازشگر</h4>
            <h2 style="margin:5px 0 0 0; color:white;">Decision Tree AI</h2>
        </div>
    """, unsafe_allow_html=True)
with kpi3:
    st.markdown("""
        <div class="metric-card card-teal">
            <h4 style="margin:0; color:#e0e0e0;">نوع ارزیابی</h4>
            <h2 style="margin:5px 0 0 0; color:white;">تحلیل بی‌درنگ (Real-Time)</h2>
        </div>
    """, unsafe_allow_html=True)

# ۷. بخش اصلی: فرم در سمت راست و نمودار اهمیت ویژگی‌ها در سمت چپ
col_form, col_info = st.columns([1.2, 1])

with col_form:
    with st.form("patient_form"):
        st.markdown("<h3 style='color:#1e3c72; text-align:right;'>📋 ورود مقادیر آزمایشگاهی و نوار قلب بیمار</h3>", unsafe_allow_html=True)
        
        user_inputs = {}
        input_cols = st.columns(2)
        
        for i, feat in enumerate(features):
            label_title, unit_help = FEATURE_LABELS.get(feat, (f"🔹 {feat}", "مقدار عددی"))
            with input_cols[i % 2]:
                user_inputs[feat] = st.number_input(
                    label=label_title,
                    value=0.0,
                    step=0.05,
                    format="%.2f",
                    help=f"واحد اندازه‌گیری: {unit_help}"
                )
        
        st.markdown("<br>", unsafe_allow_html=True)
        submit_button = st.form_submit_button("🚀 اجرای تحلیل هوشمند و ترسیم نمودارها", use_container_width=True)

with col_info:
    st.markdown("<h3 style='color:#1e3c72; text-align:right;'>📊 وزن و اهمیت هر شاخص در تصمیم مدل</h3>", unsafe_allow_html=True)
    
    # رسم نمودار اهمیت ویژگی‌های مدل (Feature Importance)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_ * 100
        fig_imp, ax_imp = plt.subplots(figsize=(6, 4.2))
        fig_imp.patch.set_facecolor('#ffffff')
        ax_imp.set_facecolor('#f8f9fa')
        
        colors = ['#ff416c', '#ff4b2b', '#764ba2', '#667eea', '#11998e', '#38ef7d'][:len(features)]
        y_pos = np.arange(len(features))
        
        bars = ax_imp.barh(y_pos, importances, color=colors, height=0.6, edgecolor='none')
        ax_imp.set_yticks(y_pos)
        ax_imp.set_yticklabels(features, fontsize=11, fontweight='bold', color='#2c3e50')
        ax_imp.set_xlabel('Importance (%)', fontsize=10, fontweight='bold')
        ax_imp.set_title('Model Feature Importance (%)', fontsize=12, fontweight='bold', color='#1e3c72')
        ax_imp.spines['top'].set_visible(False)
        ax_imp.spines['right'].set_visible(False)
        
        # نوشتن درصد کنار هر میله
        for bar in bars:
            width = bar.get_width()
            ax_imp.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width:.1f}%',
                        va='center', ha='left', fontsize=9, fontweight='bold', color='#333')
        ax_imp.set_xlim(0, max(importances) + 18 if max(importances) > 0 else 100)
        plt.tight_layout()
        st.pyplot(fig_imp)

# ۸. بخش نمایش نتایج و نمودارهای بیمار پس از کلیک روی دکمه
if submit_button:
    input_df = pd.DataFrame([user_inputs], columns=features)
    prediction = model.predict(input_df)[0]
    
    probs = [0.5, 0.5]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        # تطبیق طول آرایه در صورت تک‌کلاسه بودن احتمالی
        if len(probs) == 1:
            probs = [1.0 - probs[0], probs[0]] if prediction == 1 else [probs[0], 1.0 - probs[0]]

    confidence = max(probs) * 100

    st.markdown("---")
    st.markdown("<h2 style='text-align: center; color: #1e3c72;'>📈 گزارش گرافیکی و نتیجه ارزیابی هوشمند</h2>", unsafe_allow_html=True)

    # کارت بزرگ نتیجه تشخیص
    if prediction == 1:
        st.markdown(f"""
            <div class="metric-card card-danger" style="padding: 25px;">
                <h2 style="margin:0; color:white;">⚠️ هشدار بالینی: شواهد آریتمی قلبی شناسایی شد!</h2>
                <p style="font-size:18px; margin-top:10px; color:#ffe6e6;">
                    مدل هوش مصنوعی با اطمینان <b>{confidence:.1f}%</b> الگوی پارامترهای واردشده را منطبق بر آریتمی قلبی تشخیص داده است.
                </p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="metric-card card-teal" style="padding: 25px;">
                <h2 style="margin:0; color:white;">✅ وضعیت طبیعی (Normal Sinus Rhythm)</h2>
                <p style="font-size:18px; margin-top:10px; color:#e6fff2;">
                    مدل هوش مصنوعی با اطمینان <b>{confidence:.1f}%</b> وضعیت شاخص‌های بیمار را نرمال و بدون آریتمی ارزیابی کرد.
                </p>
            </div>
        """, unsafe_allow_html=True)

    # دو نمودار تحلیلی در کنار هم
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("<h4 style='text-align:center; color:#2c3e50;'>🎯 نمودار احتمال ")