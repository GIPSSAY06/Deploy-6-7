import os
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO, StringIO
import base64
from sklearn.model_selection import train_test_split

from django.shortcuts import render
import matplotlib
matplotlib.use('Agg')


# ==============================================================
# CACHÉ GLOBAL (se ejecuta una sola vez cuando arranca el servidor)
# ==============================================================
_cached_data = None

def get_cached_data():
    global _cached_data
    if _cached_data is not None:
        return _cached_data

    print("Cargando y procesando dataset por primera vez... (esto puede tardará unos segundos")
    df = cargar_dataset()

    # Particionado
    train_set, val_set, test_set = train_val_test_split(df, stratify='protocol_type')

    # X y y para código 10
    X_df = df.drop(columns=['class', 'difficulty'], errors='ignore')
    y_df = df['class']
    X_train = train_set.drop(columns=['class', 'difficulty'], errors='ignore')
    y_train = train_set['class']
    X_val = val_set.drop(columns=['class', 'difficulty'], errors='ignore')

    # Preparador personalizado (código 10)
    data_preparer = DataFramePreparer()
    data_preparer.fit(X_df)
    X_train_prep = data_preparer.transform(X_train)
    X_val_prep = data_preparer.transform(X_val)

    # Modelo entrenado
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=5000)
    clf.fit(X_train_prep, y_train)

    # Guardamos todo en caché
    _cached_data = {
        'df': df,
        'train_set': train_set,
        'X_train': X_train,
        'X_train_prep': X_train_prep,
        'X_val_prep': X_val_prep,
        'clf': clf,
        'data_preparer': data_preparer,
    }
    print("Dataset procesado y guardado en caché!")
    return _cached_data

# ==============================================================
# FUNCIÓN PARA CONVERTIR GRÁFICO A BASE64
# ==============================================================
def plot_to_base64():
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.clf()
    plt.close()
    return img_base64


# ==============================================================
# CARGAR DATASET
# ==============================================================
def cargar_dataset():
    ruta = os.path.join(os.path.dirname(__file__), 'train.arff')
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"Archivo no encontrado: {ruta}")
    
    with open(ruta, 'r', encoding='utf-8') as f:
        contenido = f.read()
    
    if '@data' in contenido.lower():
        lineas = contenido.splitlines()
        data_start = next((i for i, l in enumerate(lineas) if l.strip().lower().startswith('@data')), None)
        if data_start is None:
            raise ValueError("No se encontró @data")
        datos = '\n'.join(lineas[data_start + 1:])
        df = pd.read_csv(StringIO(datos), header=None)
    else:
        df = pd.read_csv(ruta)

    columnas = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment',
        'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted',
        'num_root', 'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
        'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
        'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
        'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
        'class', 'difficulty'
    ]
    
    if len(df.columns) == len(columnas):
        df.columns = columnas
    elif len(df.columns) == len(columnas) - 1:
        df.columns = columnas[:-1]
    
    return df


# ==============================================================
# FUNCIÓN DE PARTICIONADO GLOBAL (AHORA SÍ LA VEN TODAS LAS VISTAS)
# ==============================================================
def train_val_test_split(df, rstate=42, shuffle=True, stratify=None):
    strat = df[stratify] if stratify else None
    train_set, test_set = train_test_split(df, test_size=0.4, random_state=rstate, shuffle=shuffle, stratify=strat)
    strat = test_set[stratify] if stratify else None
    val_set, test_set = train_test_split(test_set, test_size=0.5, random_state=rstate, shuffle=shuffle, stratify=strat)
    return train_set, val_set, test_set

# ==============================================================
# CLASE PERSONALIZADA PARA PREPROCESAMIENTO (CORREGIDA CON IMPORTS)
# ==============================================================
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
import numpy as np

class DataFramePreparer:
    def __init__(self):
        self.num_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy="median")),
            ('rbst_scaler', RobustScaler()),
        ])
        self.cat_pipeline = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.num_attribs = None
        self.cat_attribs = None

    def fit(self, df):
        self.num_attribs = list(df.select_dtypes(exclude=['object']))
        self.cat_attribs = list(df.select_dtypes(include=['object']))
        if self.num_attribs:
            self.num_pipeline.fit(df[self.num_attribs])
        if self.cat_attribs:
            self.cat_pipeline.fit(df[self.cat_attribs])
        return self

    def transform(self, df):
        num_data = self.num_pipeline.transform(df[self.num_attribs]) if self.num_attribs else np.array([]).reshape(len(df), 0)
        cat_data = self.cat_pipeline.transform(df[self.cat_attribs]) if self.cat_attribs else np.array([]).reshape(len(df), 0)
        full_data = np.hstack([num_data, cat_data])
        columns = (self.num_attribs if self.num_attribs else []) + \
                  (list(self.cat_pipeline.get_feature_names_out(self.cat_attribs)) if self.cat_attribs else [])
        return pd.DataFrame(full_data, columns=columns, index=df.index)

# ==============================================================
# VISTAS
# ==============================================================

def home(request):
    return render(request, 'myapp/index.html')


# ==================== CÓDIGO 6 (ANÁLISIS EXPLORATORIO) ====================
# ==================== CÓDIGO 6 (ANÁLISIS EXPLORATORIO - ULTRARRÁPIDO CON CACHÉ) ====================
def codigo6(request):
    try:
        # Usamos la caché global para que todo esté precalculado
        cache = get_cached_data()
        df = cache['df']

        # Tablas (todo igual que antes)
        head_html = df.head(10).to_html(classes='table table-striped table-bordered', index=False)
        describe_html = df.describe().to_html(classes='table table-striped table-bordered')
        protocol_counts = df["protocol_type"].value_counts().to_frame("Cantidad").to_html(classes='table table-sm')
        class_counts = df["class"].value_counts().to_frame("Cantidad").to_html(classes='table table-sm')

        # 1. Histograma protocol_type
        plt.figure(figsize=(9,6))
        df["protocol_type"].hist(color='#3498db')
        plt.title("Distribución de protocol_type")
        protocol_hist = plot_to_base64()

        # 2. Histogramas generales
        plt.figure(figsize=(20,15))
        df.hist(bins=50, figsize=(20,15), color='#2ecc71', edgecolor='black')
        plt.suptitle("Histogramas de variables numéricas")
        overall_hist = plot_to_base64()

        # 3. Matriz de correlación
        numeric_df = df.select_dtypes(include='number')
        corr = numeric_df.corr()
        plt.figure(figsize=(14,11))
        plt.matshow(corr, cmap='coolwarm', fignum=1)
        plt.colorbar()
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.columns)), corr.columns)
        plt.title("Matriz de Correlación")
        corr_heat = plot_to_base64()

        # 4. Scatter matrix
        atributos = ["same_srv_rate", "dst_host_srv_count", "dst_host_same_srv_rate"]
        plt.figure(figsize=(12,9))
        from pandas.plotting import scatter_matrix
        scatter_matrix(df[atributos], alpha=0.8, figsize=(12,9), diagonal='kde', color='#9b59b6')
        scatter_plot = plot_to_base64()

        context = {
            'head_html': head_html,
            'describe_html': describe_html,
            'protocol_counts': protocol_counts,
            'class_counts': class_counts,
            'protocol_hist': protocol_hist,
            'overall_hist': overall_hist,
            'corr_heat': corr_heat,
            'scatter_plot': scatter_plot,
        }
        return render(request, 'myapp/codigo6.html', context)

    except Exception as e:
        return render(request, 'myapp/codigo6.html', {'error': str(e)})


# ==================== CÓDIGO 7 (PARTICIONADO 2x2) ====================
def codigo7(request):
    try:
        df = cargar_dataset()

        # Usamos la función global
        train_set, val_set, test_set = train_val_test_split(df, stratify='protocol_type')

        lengths = {
            'total': len(df),
            'train': len(train_set),
            'val': len(val_set),
            'test': len(test_set),
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Distribución estratificada de protocol_type', fontsize=18, fontweight='bold')

        df["protocol_type"].hist(ax=axes[0,0], alpha=0.8, color='#1f77b4', bins=10)
        axes[0,0].set_title('Dataset Completo')
        train_set["protocol_type"].hist(ax=axes[0,1], alpha=0.8, color='#ff7f0e', bins=10)
        axes[0,1].set_title('Training Set (~60%)')
        val_set["protocol_type"].hist(ax=axes[1,0], alpha=0.8, color='#2ca02c', bins=10)
        axes[1,0].set_title('Validation Set (~20%)')
        test_set["protocol_type"].hist(ax=axes[1,1], alpha=0.8, color='#d62728', bins=10)
        axes[1,1].set_title('Test Set (~20%)')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        hist_img = plot_to_base64()

        context = {
            'lengths': lengths,
            'hist_img': hist_img,
            'filename': 'train.arff',
        }

        return render(request, 'myapp/codigo7.html', context)

    except Exception as e:
        return render(request, 'myapp/codigo7.html', {'error': str(e)})


# ==================== CÓDIGO 8 (PREPROCESAMIENTO) ====================
def codigo8(request):
    try:
        df = cargar_dataset()

        # AHORA SÍ FUNCIONA: usamos la función global
        train_set, _, _ = train_val_test_split(df, stratify='protocol_type')
        X_train = train_set.drop(columns=['class', 'difficulty'], errors='ignore')

        # OneHotEncoder
        from sklearn.preprocessing import OneHotEncoder
        oh_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        protocol_type_oh = oh_encoder.fit_transform(X_train[['protocol_type']])
        protocol_type_df = pd.DataFrame(
            protocol_type_oh,
            columns=oh_encoder.get_feature_names_out(['protocol_type'])
        )

        # RobustScaler
        from sklearn.preprocessing import RobustScaler
        robust_scaler = RobustScaler()
        scaled_data = robust_scaler.fit_transform(X_train[['src_bytes', 'dst_bytes']])
        scaled_df = pd.DataFrame(
            scaled_data,
            columns=['src_bytes_scaled', 'dst_bytes_scaled']
        )

                # Tablas pequeñas (mantienen el tamaño compacto)
        head_original = X_train[['protocol_type', 'src_bytes', 'dst_bytes']].head(10).to_html(
            classes='table table-sm table-bordered', index=False)
        head_onehot = protocol_type_df.head(10).to_html(
            classes='table table-sm table-bordered', index=False)
        head_scaled = scaled_df.head(10).to_html(
            classes='table table-sm table-bordered', index=False)

        # Tabla final GRANDE
        x_train_head = X_train.head(10).to_html(
            classes='table table-striped table-bordered table-hover shadow', index=False)

        context = {
            'head_original': head_original,
            'head_onehot': head_onehot,
            'head_scaled': head_scaled,
            'protocol_categories': list(oh_encoder.categories_[0]),
            'x_train_head': x_train_head,  # ← AÑADIDA
        }

        return render(request, 'myapp/codigo8.html', context)

    except Exception as e:
        return render(request, 'myapp/codigo8.html', {'error': str(e)})
    
    # ==================== CÓDIGO 9 (PIPELINE COMPLETO) ====================
def codigo9(request):
    try:
        df = cargar_dataset()

        # Recalculamos train_set
        train_set, _, _ = train_val_test_split(df, stratify='protocol_type')
        X_train = train_set.drop(columns=['class', 'difficulty'], errors='ignore')

        # 1. Pipeline para atributos numéricos
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import RobustScaler

        num_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy="median")),
            ('rbst_scaler', RobustScaler()),
        ])

        X_train_num = X_train.select_dtypes(exclude=['object'])
        X_train_num_prep = num_pipeline.fit_transform(X_train_num)
        X_train_num_prep_df = pd.DataFrame(
            X_train_num_prep,
            columns=X_train_num.columns,
            index=X_train_num.index
        )

        # 2. Pipeline completo (numérico + categórico)
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        num_attribs = list(X_train.select_dtypes(exclude=['object']))
        cat_attribs = list(X_train.select_dtypes(include=['object']))

        full_pipeline = ColumnTransformer([
            ("num", num_pipeline, num_attribs),
            ("cat", OneHotEncoder(), cat_attribs),
        ])

        X_train_full_prep = full_pipeline.fit_transform(X_train)

        # Columnas para el DataFrame final (usamos get_dummies para nombres)
        dummy_cols = pd.get_dummies(X_train[cat_attribs]).columns
        all_cols = num_attribs + list(dummy_cols)
        X_train_full_prep_df = pd.DataFrame(
            X_train_full_prep.toarray() if hasattr(X_train_full_prep, "toarray") else X_train_full_prep,
            columns=all_cols,
            index=X_train.index
        )

        # Tablas head(10)
        head_original_num = X_train_num.head(10).to_html(classes='table table-sm table-bordered', index=False)
        head_num_prep = X_train_num_prep_df.head(10).to_html(classes='table table-sm table-bordered', index=False)
        head_full_prep = X_train_full_prep_df.head(10).to_html(classes='table table-sm table-bordered', index=False)
        head_x_train = X_train.head(10).to_html(classes='table table-striped table-bordered shadow', index=False)

        context = {
            'head_original_num': head_original_num,
            'head_num_prep': head_num_prep,
            'head_full_prep': head_full_prep,
            'head_x_train': head_x_train,
            'num_attribs_count': len(num_attribs),
            'cat_attribs_count': len(cat_attribs),
        }

        return render(request, 'myapp/codigo9.html', context)

    except Exception as e:
        return render(request, 'myapp/c ninth.html', {'error': str(e)})
    
# ==================== CÓDIGO 10 (PREPARADOR PERSONALIZADO + LOGISTIC REGRESSION - ULTRARRÁPIDO) ====================
def codigo10(request):
    try:
        # Usamos la caché global (todo ya precalculado)
        cache = get_cached_data()

        # Datos ya preparados
        head_original = cache['X_train'].head(10).to_html(classes='table table-striped table-bordered', index=False)
        head_train_prep = cache['X_train_prep'].head(10).to_html(classes='table table-sm table-bordered', index=False)
        head_val_prep = cache['X_val_prep'].head(10).to_html(classes='table table-sm table-bordered', index=False)

        clf = cache['clf']

        context = {
            'head_original': head_original,
            'head_train_prep': head_train_prep,
            'head_val_prep': head_val_prep,
            'model_name': 'LogisticRegression',
            'max_iter': 5000,
            'classes': list(clf.classes_),
            'n_features': cache['X_train_prep'].shape[1],
            'n_samples_train': cache['X_train_prep'].shape[0],
        }

        return render(request, 'myapp/codigo10.html', context)

    except Exception as e:
        return render(request, 'myapp/codigo10.html', {'error': str(e)})