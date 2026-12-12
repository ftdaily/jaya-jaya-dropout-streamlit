"""Prediksi Risiko Dropout: Jaya Jaya Institut (Streamlit).

Cara menjalankan lokal:
    pip install -r requirements.txt
    streamlit run app.py
"""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Risiko Dropout: Jaya Jaya Institut', layout='wide')

NUMERIC_FEATURES = [
    'Application_order', 'Daytime_evening_attendance', 'Previous_qualification_grade',
    'Admission_grade', 'Displaced', 'Educational_special_needs', 'Debtor',
    'Tuition_fees_up_to_date', 'Gender', 'Scholarship_holder', 'Age_at_enrollment',
    'International', 'Curricular_units_1st_sem_credited',
    'Curricular_units_1st_sem_enrolled', 'Curricular_units_1st_sem_evaluations',
    'Curricular_units_1st_sem_approved', 'Curricular_units_1st_sem_grade',
    'Curricular_units_1st_sem_without_evaluations',
    'Curricular_units_2nd_sem_credited', 'Curricular_units_2nd_sem_enrolled',
    'Curricular_units_2nd_sem_evaluations', 'Curricular_units_2nd_sem_approved',
    'Curricular_units_2nd_sem_grade',
    'Curricular_units_2nd_sem_without_evaluations', 'Unemployment_rate',
    'Inflation_rate', 'GDP',
]
CATEGORICAL_FEATURES = [
    'Marital_status', 'Application_mode', 'Course', 'Previous_qualification',
    'Nacionality', 'Mothers_qualification', 'Fathers_qualification',
    'Mothers_occupation', 'Fathers_occupation',
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_PATH = Path(__file__).resolve().parent / 'model' / 'dropout_pipeline.joblib'
CATEGORY_PATH = Path(__file__).resolve().parent / 'data' / 'category_labels.json'
if not CATEGORY_PATH.exists():
    st.error('Kamus kategori belum tersedia. Sertakan data/category_labels.json saat deploy.')
    st.stop()
CATEGORY_LABELS = json.loads(CATEGORY_PATH.read_text(encoding='utf-8'))


@st.cache_resource
def load_model(model_version):
    return joblib.load(MODEL_PATH)


def select_from_dict(label, mapping, default):
    options = list(mapping.keys())
    return st.selectbox(
        label, options, index=options.index(default),
        format_func=lambda code: mapping[code],
    )


def select_code(label, codes, default, field):
    selected = st.selectbox(
        label, codes, index=codes.index(default),
        format_func=lambda code: f'{CATEGORY_LABELS[field][str(code)]} (kode {code})',
    )
    return selected


def select_ya_tidak(label, default_ya):
    selected = st.selectbox(label, ['Tidak', 'Ya'], index=1 if default_ya else 0)
    return 1 if selected == 'Ya' else 0


def prepare_input(row, model):
    """Periksa fitur form dan ikuti urutan kolom pipeline yang dilatih."""
    expected = list(model.feature_names_in_)
    missing = sorted(set(expected) - set(row))
    extra = sorted(set(row) - set(expected))
    if missing or extra:
        raise ValueError(f'Fitur tidak sesuai model. Kurang: {missing}; berlebih: {extra}.')
    return pd.DataFrame([row])[expected]


st.title('Prediksi Risiko Dropout')
st.caption('Jaya Jaya Institut. Prediksi Dropout atau Graduate setelah semester 1 dan 2 selesai.')

# 1) Profil mahasiswa
st.subheader('Profil mahasiswa')
col1, col2 = st.columns(2)
with col1:
    marital_status = select_from_dict(
        'Status pernikahan',
        {1: 'Single', 2: 'Married', 3: 'Widower', 4: 'Divorced',
         5: 'Facto union', 6: 'Legally separated'},
        default=1,
    )
    gender_label = st.selectbox('Jenis kelamin', ['Perempuan', 'Laki-laki'], index=0)
    gender = {'Perempuan': 0, 'Laki-laki': 1}[gender_label]
    age_at_enrollment = st.number_input('Usia saat enrollment', 15, 70, 20)
with col2:
    nacionality = select_from_dict(
        'Kewarganegaraan',
        {1: 'Portuguese', 2: 'German', 6: 'Spanish', 11: 'Italian',
         13: 'Dutch', 14: 'English', 17: 'Lithuanian', 21: 'Angolan',
         22: 'Cape Verdean', 24: 'Guinean', 25: 'Mozambican',
         26: 'Santomean', 32: 'Turkish', 41: 'Brazilian', 62: 'Romanian',
         100: 'Moldova', 101: 'Mexican', 103: 'Ukrainian', 105: 'Russian',
         108: 'Cuban', 109: 'Colombian'},
        default=1,
    )
    international = 1 if st.toggle('Mahasiswa internasional (Ya/Tidak)', value=False) else 0

# 2) Jalur masuk
st.subheader('Jalur masuk')
col1, col2 = st.columns(2)
with col1:
    course = select_from_dict(
        'Program studi',
        {33: 'Biofuel Production Technologies',
         171: 'Animation and Multimedia Design',
         8014: 'Social Service (evening)', 9003: 'Agronomy',
         9070: 'Communication Design', 9085: 'Veterinary Nursing',
         9119: 'Informatics Engineering', 9130: 'Equinculture',
         9147: 'Management', 9238: 'Social Service', 9254: 'Tourism',
         9500: 'Nursing', 9556: 'Oral Hygiene',
         9670: 'Advertising and Marketing Management',
         9773: 'Journalism and Communication', 9853: 'Basic Education',
         9991: 'Management (evening)'},
        default=9238,
    )
    application_mode = select_from_dict(
        'Jalur pendaftaran',
        {1: '1st phase - general', 2: 'Ordinance 612/93',
         5: '1st phase - Azores special',
         7: 'Holders of other higher courses', 10: 'Ordinance 854-B/99',
         15: 'International student', 16: '1st phase - Madeira special',
         17: '2nd phase - general', 18: '3rd phase - general',
         26: 'Ordinance 533-A/99 b2', 27: 'Ordinance 533-A/99 b3',
         39: 'Over 23 years old', 42: 'Transfer', 43: 'Change of course',
         44: 'Technological specialization diploma',
         51: 'Change of institution/course', 53: 'Short cycle diploma',
         57: 'Change of institution/course (International)'},
        default=17,
    )
    application_order = st.number_input('Urutan pilihan program studi (0 = pilihan pertama)', 0, 9, 1)
with col2:
    daytime_label = st.selectbox(
        'Waktu kuliah', ['Daytime', 'Evening'], index=0
    )
    daytime_evening_attendance = {'Daytime': 1, 'Evening': 0}[daytime_label]
    previous_qualification = select_from_dict(
        'Pendidikan sebelumnya',
        {1: 'Secondary education', 2: "Higher education - bachelor's",
         3: 'Higher education - degree', 4: "Higher education - master's",
         5: 'Higher education - doctorate', 6: 'Frequency of higher education',
         9: '12th year not completed', 10: '11th year not completed',
         12: 'Other - 11th year', 14: '10th year', 15: '10th year (alt)',
         19: 'Basic education 3rd cycle', 38: 'Basic education 2nd cycle',
         39: 'Technological specialization course',
         40: 'Higher education degree 1st cycle',
         42: 'Professional higher technical course',
         43: 'Higher education master 2nd cycle'},
        default=1,
    )
    previous_qualification_grade = st.number_input(
        'Nilai pendidikan sebelumnya (0-200)', 0.0, 200.0, 133.1, step=0.1, format='%.2f'
    )
    admission_grade = st.number_input(
        'Nilai masuk (0-200)', 0.0, 200.0, 126.1, step=0.1, format='%.2f'
    )

# 3) Keluarga & sosial ekonomi
st.subheader('Keluarga & sosial ekonomi')
col1, col2 = st.columns(2)
with col1:
    mothers_qualification = select_code(
        'Pendidikan ibu (kode kategori)',
        [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 14, 18, 19, 22, 26, 27, 29, 30,
         34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44],
        default=19,
        field='Mothers_qualification',
    )
    fathers_qualification = select_code(
        'Pendidikan ayah (kode kategori)',
        [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 18, 19, 20, 22, 25, 26,
         27, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44],
        default=19,
        field='Fathers_qualification',
    )
    mothers_occupation = select_code(
        'Pekerjaan ibu (kode kategori)',
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 122, 123, 125, 131, 132,
         134, 141, 143, 144, 151, 152, 153, 171, 173, 175, 191, 192, 193, 194],
        default=5,
        field='Mothers_occupation',
    )
    fathers_occupation = select_code(
        'Pekerjaan ayah (kode kategori)',
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 101, 102, 103, 112, 114,
         121, 122, 123, 124, 131, 132, 134, 135, 141, 143, 144, 151, 152,
         153, 154, 161, 163, 171, 172, 174, 175, 181, 182, 183, 192, 193,
         194, 195],
        default=7,
        field='Fathers_occupation',
    )
with col2:
    displaced = select_ya_tidak('Status displaced', default_ya=True)
    educational_special_needs = select_ya_tidak(
        'Kebutuhan pendidikan khusus', default_ya=False
    )
    debtor = select_ya_tidak('Memiliki tunggakan (debtor)', default_ya=False)
    tuition_fees_up_to_date = select_ya_tidak(
        'SPP lunas tepat waktu', default_ya=True
    )
    scholarship_holder = select_ya_tidak('Penerima beasiswa', default_ya=False)

# 4) Performa semester 1 & 2
col1, col2 = st.columns(2)
with col1:
    st.subheader('Performa semester 1')
    units_1st_sem_credited = st.number_input(
        'Unit ter-kredit semester 1', 0, 30, 0
    )
    units_1st_sem_enrolled = st.number_input(
        'Unit diikuti semester 1', 0, 30, 6
    )
    units_1st_sem_evaluations = st.number_input(
        'Jumlah evaluasi semester 1', 0, 60, 8
    )
    units_1st_sem_approved = st.number_input(
        'Unit lulus semester 1', 0, 30, 5
    )
    units_1st_sem_grade = st.number_input(
        'Nilai rata-rata semester 1 (0-20)', 0.0, 20.0, 12.29, step=0.1, format='%.2f'
    )
    units_1st_sem_without_evaluations = st.number_input(
        'Unit tanpa evaluasi semester 1', 0, 20, 0
    )
with col2:
    st.subheader('Performa semester 2')
    units_2nd_sem_credited = st.number_input(
        'Unit ter-kredit semester 2', 0, 30, 0
    )
    units_2nd_sem_enrolled = st.number_input(
        'Unit diikuti semester 2', 0, 30, 6
    )
    units_2nd_sem_evaluations = st.number_input(
        'Jumlah evaluasi semester 2', 0, 60, 8
    )
    units_2nd_sem_approved = st.number_input(
        'Unit lulus semester 2', 0, 30, 5
    )
    units_2nd_sem_grade = st.number_input(
        'Nilai rata-rata semester 2 (0-20)', 0.0, 20.0, 12.20, step=0.1, format='%.2f'
    )
    units_2nd_sem_without_evaluations = st.number_input(
        'Unit tanpa evaluasi semester 2', 0, 20, 0
    )

# 5) Kondisi makro saat enrollment
st.subheader('Data ekonomi tahun masuk')
col1, col2, col3 = st.columns(3)
with col1:
    unemployment_rate = st.number_input(
        'Pengangguran (%)', 0.0, 30.0, 11.1, step=0.1
    )
with col2:
    inflation_rate = st.number_input(
        'Inflasi (%)', -10.0, 20.0, 1.4, step=0.1
    )
with col3:
    gdp = st.number_input('Pertumbuhan GDP (%)', -10.0, 10.0, 0.32, step=0.01, format='%.2f')

if not MODEL_PATH.exists():
    st.error(
        'File model tidak ditemukan: model/dropout_pipeline.joblib. '
        'Pastikan file model tersedia di folder model/ pada direktori aplikasi.'
    )
    st.stop()

model = load_model(hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest())
if list(model.feature_names_in_) != FEATURES:
    st.error('Daftar fitur form berbeda dari model. Gunakan aplikasi dan model dari versi yang sama.')
    st.stop()

with st.expander('Catatan penggunaan'):
    st.markdown(
        '- Nilai awal hanya contoh. Ganti dengan data mahasiswa.\n'
        '- Model memakai hasil kedua semester. Hasilnya bahan pertimbangan bimbingan.\n'
        '- Model dilatih hanya dari status Dropout dan Graduate. Mahasiswa Enrolled hanya diprediksi.\n'
        '- Batas 30% dan 50% adalah aturan tampilan, belum dikalibrasi.\n'
        '- Label kategori mengikuti UCI. Status displaced mengikuti catatan institusi.'
    )

semester_complete = st.checkbox('Semester 1 dan 2 sudah lengkap')

if st.button('Prediksi risiko dropout', type='primary'):
    if not semester_complete:
        st.error('Centang dulu: semester 1 dan 2 sudah lengkap.')
        st.stop()
    row = {
        'Application_order': application_order,
        'Daytime_evening_attendance': daytime_evening_attendance,
        'Previous_qualification_grade': previous_qualification_grade,
        'Admission_grade': admission_grade,
        'Displaced': displaced,
        'Educational_special_needs': educational_special_needs,
        'Debtor': debtor,
        'Tuition_fees_up_to_date': tuition_fees_up_to_date,
        'Gender': gender,
        'Scholarship_holder': scholarship_holder,
        'Age_at_enrollment': age_at_enrollment,
        'International': international,
        'Curricular_units_1st_sem_credited': units_1st_sem_credited,
        'Curricular_units_1st_sem_enrolled': units_1st_sem_enrolled,
        'Curricular_units_1st_sem_evaluations': units_1st_sem_evaluations,
        'Curricular_units_1st_sem_approved': units_1st_sem_approved,
        'Curricular_units_1st_sem_grade': units_1st_sem_grade,
        'Curricular_units_1st_sem_without_evaluations':
            units_1st_sem_without_evaluations,
        'Curricular_units_2nd_sem_credited': units_2nd_sem_credited,
        'Curricular_units_2nd_sem_enrolled': units_2nd_sem_enrolled,
        'Curricular_units_2nd_sem_evaluations': units_2nd_sem_evaluations,
        'Curricular_units_2nd_sem_approved': units_2nd_sem_approved,
        'Curricular_units_2nd_sem_grade': units_2nd_sem_grade,
        'Curricular_units_2nd_sem_without_evaluations':
            units_2nd_sem_without_evaluations,
        'Unemployment_rate': unemployment_rate,
        'Inflation_rate': inflation_rate,
        'GDP': gdp,
        'Marital_status': marital_status,
        'Application_mode': application_mode,
        'Course': course,
        'Previous_qualification': previous_qualification,
        'Nacionality': nacionality,
        'Mothers_qualification': mothers_qualification,
        'Fathers_qualification': fathers_qualification,
        'Mothers_occupation': mothers_occupation,
        'Fathers_occupation': fathers_occupation,
    }
    try:
        features_df = prepare_input(row, model)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    proba = model.predict_proba(features_df)
    classes = list(getattr(model, 'classes_', [0, 1]))
    class_index = classes.index(1) if 1 in classes else 1
    p1 = float(proba[0][class_index])

    st.subheader('Hasil prediksi')
    st.metric('Probabilitas dropout', f'{p1 * 100:.1f}%')
    st.write('Prediksi status: **{}**'.format('Dropout' if p1 >= 0.5 else 'Graduate'))
    st.progress(min(p1, 1.0))
    if p1 < 0.30:
        risk_text = 'Risiko rendah. Pantau berkala.'
    elif p1 < 0.50:
        risk_text = 'Risiko sedang. Cek dan tawarkan dukungan.'
    else:
        risk_text = 'Risiko tinggi. Prioritaskan bimbingan.'
    st.write(f'**{risk_text}**')
