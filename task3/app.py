import streamlit as st
import pandas as pd
import numpy as np
import os

from scipy import stats
from statsmodels.stats.power import TTestIndPower 

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

from google import genai
from google.genai import types
from dotenv import load_dotenv

import warnings
warnings.filterwarnings('ignore')


sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

#GEMINI
# GEMINI_API_KEY = "SECRET KEY"
load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if GEMINI_API_KEY:
    ai_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    ai_client = None

# Streamlit
st.set_page_config(
    page_title="Mail Retention Analytics App",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def prepare_data(filepath):
    """
    Підготовка датасету: бінаризаці колонок buyer, group_1, group_2, group_3, group_4;
    форматування дат; додовання нових стовпців
    """
    try:
        df = pd.read_csv(filepath, delimiter=';')
    except Exception as e:
        st.error(f"Помилка завантаження файлу: {e}")
        return None

    df['buyer'] = df['buyer'].replace({'Not Buyer': 0, 'Buyer': 1})
    df['date'] = pd.to_datetime(df['date'], format='%d.%m.%Y', errors='coerce')

    time_cols = ['last_answer_timestamp', 'confirm_timestamp']
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')

    time_cols_s = ['delivery_ts', 'send_ts', 'read_ts', 'click_ts']
    for col in time_cols_s:
        df[col] = pd.to_datetime(df[col], unit='s', errors='coerce')

    group_cols = ['group_1', 'group_2', 'group_3', 'group_4']
    for col in group_cols:
        df[col] = df[col].replace({'Test': 1, 'Control': 0})

    credit_cols = ['not_free_credits', 'total_credits']
    for col in credit_cols:
        df[col] = df[col].fillna(0)

    df['is_open'] = df['read_ts'].notna().astype(int)
    df['is_click'] = df['click_ts'].notna().astype(int)
    df['paid_spend'] = (df['not_free_credits'] > 0).astype(int)
    df['any_spend'] = (df['total_credits'] > 0).astype(int)

    df['delivery_ts_send_ts'] = (df['delivery_ts'] - df['send_ts']).dt.total_seconds()
    df['send_ts_read_ts'] = (df['read_ts'] - df['send_ts']).dt.total_seconds()
    df['read_ts_click_ts'] = (df['click_ts'] - df['read_ts']).dt.total_seconds()

    df['read_to_answer_s'] = (df['last_answer_timestamp'] - df['click_ts']).dt.total_seconds()
    df['account_age_at_answer_h'] = (df['last_answer_timestamp'] - df['confirm_timestamp']).dt.total_seconds() / 3600

    for col in ['delivery_ts_send_ts', 'send_ts_read_ts', 'read_ts_click_ts']:
        df[col] = np.where(df[col] < 0, np.nan, df[col])

    df['read_to_answer_s'] = np.where(df['read_to_answer_s'] <= 0, np.nan, df['read_to_answer_s'])
    df['account_age_at_answer_h'] = np.where(df['account_age_at_answer_h'] < 0, np.nan, df['account_age_at_answer_h'])
    
    return df


def analysis(df, group_n='group_1'):
    """
    Розрахунок метрик для окремої групи
    """
    rule_stats = df.groupby(by=['rule', 'response', group_n, ]).agg(
                                            sent=('delivery_id', 'count'),
                                            open=('is_open', 'sum'),
                                            click=('is_click', 'sum'),
                                            paid=('paid_spend', 'sum'),
                                            total_paid=('not_free_credits', 'sum'),
                                            total_all_credits=('total_credits', 'sum'),

                                            median_open_delay_h=('send_ts_read_ts', lambda x: x.median() / 3600),
                                            median_click_delay_h=('read_ts_click_ts', lambda x: x.median() / 3600),

                                            median_read_to_answer_h=('read_to_answer_s', 'median'),
                                            median_account_age_at_answer_h=('account_age_at_answer_h', 'median')
                                          ).reset_index()
    
    rule_stats['or %'] = round((rule_stats['open'] / rule_stats['sent']) * 100, 3)
    rule_stats['ctr %'] = round((rule_stats['click'] / rule_stats['sent']) * 100, 3)
    rule_stats['ctor %'] = np.where(rule_stats['open'] > 0, round((rule_stats['click'] / rule_stats['open']) * 100, 3), 0)
    rule_stats['cp %'] = np.where(rule_stats['click'] > 0, round((rule_stats['paid'] / rule_stats['click']) * 100, 3), 0)
    rule_stats['rpe'] = round(rule_stats['total_paid'] / rule_stats['sent'], 2) 
    rule_stats['paid_share %'] = np.where(rule_stats['total_all_credits'] > 0, round((rule_stats['total_paid'] / rule_stats['total_all_credits']) * 100, 3), 0)
    rule_stats['median_open_delay_h'] = round(rule_stats['median_open_delay_h'], 2)
    rule_stats['median_read_to_answer_h'] = round(rule_stats['median_read_to_answer_h'] / 3600, 2)
    
    rule_stats = rule_stats.sort_values(by=['rule', 'response', group_n]).reset_index(drop=True)

    rule_stats = rule_stats[[
                             'rule', 'response', group_n, 'sent', 'open', 'click', 'paid', 'total_paid'
                             , 'or %', 'ctr %', 'ctor %', 'cp %', 'paid_share %'
                             , 'rpe', 'median_open_delay_h', 'median_click_delay_h', 
                                'median_read_to_answer_h', 'median_account_age_at_answer_h'
                             ]]

    return rule_stats

def test_delta(df, group_n='group_1'):
    """
    Обчислення дельт для метрик (різниць між тестовою і контрольною групами)
    """
    control = df[df[group_n] == 0]
    test = df[df[group_n] == 1]
    res = pd.merge(control, test, on=['rule', 'response'],
                   suffixes=['_c', '_t'])
    
    res['delta_or %'] = res['or %_t'] - res['or %_c']
    res['delta_ctor %'] = res['ctor %_t'] - res['ctor %_c']
    res['delta_cp %'] = res['cp %_t'] - res['cp %_c']
    res['delta_rpe'] = res['rpe_t'] - res['rpe_c']
    
    res['delta_read_to_answer_h'] = (res['median_read_to_answer_h_t'] - res['median_read_to_answer_h_c']).round(3)
    res['delta_account_age_h'] = (res['median_account_age_at_answer_h_t'] - res['median_account_age_at_answer_h_c']).round(3)

    res['diff_rpe'] = np.where(res['rpe_c'] > 0, round((res['delta_rpe'] / res['rpe_c']) * 100, 3) ,
                                 np.where(res['rpe_t'] > 0, 100.0, 0)
                                )
    res['rpe_growth %'] = round(res['diff_rpe'], 3)
    res = res.sort_values(by='delta_rpe', ascending=False).reset_index(drop=True)
    res = res[[
        'rule', 'response', 
        'sent_c', 'sent_t',
        'delta_or %', 'ctor %_c', 
        'delta_ctor %','cp %_c', 
        'delta_cp %','rpe_c', 'rpe_t', 
        'delta_rpe', 'rpe_growth %'
        , 'delta_read_to_answer_h', 'delta_account_age_h'
    ]]

    return res

def get_stats(df, group_n, alpha=0.05):
    """
    Обчислення стастистичних показників:
            * alpha 
            * p_value
            * t-statistic
            * Критичне t
            * (1-β)'
            * 95% Довірчий інтервал
    """
    unique_rules = df.dropna(subset=['rule', 'response'])[['rule', 'response']].drop_duplicates()
    p_results = []
    power_analysis = TTestIndPower()

    for _, row in unique_rules.iterrows():
        r = row['rule']
        resp = row['response']

        rule_data = df[(df['rule'] == r) & (df['response'] == resp)]
        control_credits = rule_data[rule_data[group_n] == 0]['not_free_credits'].to_numpy()
        test_credits = rule_data[rule_data[group_n] == 1]['not_free_credits'].to_numpy()

        n_c, n_t = len(control_credits), len(test_credits)
        if n_c > 5 and n_t > 5:
            mean_c, mean_t = np.mean(control_credits), np.mean(test_credits)
            var_c, var_t = np.var(control_credits, ddof=1), np.var(test_credits, ddof=1)
            
            t_stat, p_val = stats.ttest_ind(control_credits, test_credits, equal_var=False)
            
            df_welch = ((var_c/n_c + var_t/n_t)**2) / ((var_c/n_c)**2/(n_c-1) + (var_t/n_t)**2/(n_t-1))
            t_crit = stats.t.ppf(1 - alpha/2, df=df_welch)
            
            se_diff = np.sqrt(var_c/n_c + var_t/n_t)
            mean_diff = mean_t - mean_c
            ci_lower = mean_diff - t_crit * se_diff
            ci_upper = mean_diff + t_crit * se_diff
            ci_str = f"[{ci_lower:.2f}; {ci_upper:.2f}]"

            pooled_std = np.sqrt((var_c + var_t) / 2)
            if pooled_std > 0:
                effect_size = abs(mean_diff) / pooled_std
                try:
                    power = power_analysis.solve_power(effect_size=effect_size, nobs1=n_c, ratio=n_t/n_c, alpha=alpha, alternative='two-sided')
                    power_str = f"{power*100:.1f}%"
                except:
                    power_str = "Н/Д"
            else:
                power_str = "0.0%"

            if np.isnan(p_val):
                p_str, status = "-1", "Помилка розрахунку"
            elif p_val <= alpha:
                status = "Стат. значущий ++"
                p_str = f"{p_val:.4f}"
            else:
                status = "Випадковий шум --"
                p_str = f"{p_val:.4f}"
        else:
            p_str, t_stat, t_crit, power_str, ci_str = "Н/Д", np.nan, np.nan, "Н/Д", "Н/Д"
            status = "Недостатньо даних --"
            
        p_results.append({
            'rule': r, 
            'response': resp, 
            'alpha (Порог)': alpha,
            'p_value': p_str, 
            't-statistic': round(t_stat, 3) if not np.isnan(t_stat) else "Н/Д",
            'Критичне t': round(t_crit, 3) if not np.isnan(t_crit) else "Н/Д",
            'Потужність (1-β)': power_str,
            '95% Довірчий інтервал': ci_str,
            'status': status
        })
    return pd.DataFrame(p_results)


def plots(report_buyers):
    """
    Побудова графіків:
     * rule-RPE
     * OR-RPE
     * rule-rpe_growth_%
     * rule-CTOR
    """
    df = report_buyers.copy()
    numeric_cols = [
        'delta_rpe', 'delta_or %', 'delta_ctor %', 'delta_cp %', 
        'rpe_growth %', 'delta_read_to_answer_h', 'delta_account_age_h'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))


    df_rpe = df.dropna(subset=['delta_rpe']).sort_values(by='delta_rpe', ascending=False).head(10)
    if not df_rpe.empty:
        sns.barplot(
            data=df_rpe, 
            x='delta_rpe', 
            y='rule', 
            hue='response', 
            ax=axes[0, 0], 
            palette='viridis'
        )
        axes[0, 0].set_title('Топ-10 правил за приростом RPE (Test - Control)')
        axes[0, 0].set_xlabel('Delta RPE')
        axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='best', fontsize='small')
    else:
        axes[0, 0].text(0.5, 0.5, 'Немає даних для Delta RPE', ha='center', va='center')


    df_or = df.dropna(subset=['delta_or %', 'delta_rpe'])
    
    if not df_or.empty:
        sns.scatterplot(
            data=df_or, 
            x='delta_or %', 
            y='delta_rpe', 
            hue='rule', 
            style='response', 
            s=120, 
            ax=axes[1, 0]
        )
        axes[1, 0].set_title('Вплив зміни Open Rate на Delta RPE')
        axes[1, 0].set_xlabel('Delta Open Rate (%)')
        axes[1, 0].set_ylabel('Delta RPE')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='best', fontsize='small')
    else:
        axes[1, 0].text(0.5, 0.5, 'Немає даних для OR', ha='center', va='center')


    df_time = df[
        df['delta_read_to_answer_h'].notna() & 
        ~df['delta_read_to_answer_h'].isin([np.inf, -np.inf])
    ].copy()
    if not df_time.empty:
        sns.barplot(
            data=df_time.sort_values(by='delta_read_to_answer_h'),
            x='delta_read_to_answer_h',
            y='rule',
            hue='response',
            ax=axes[0, 1],
            palette='coolwarm'
        )
        axes[0, 1].set_title('Зміна часу відповіді (у годинах)')
        axes[0, 1].set_xlabel('Delta Time (мінус = прискорення в Тесті)')
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='best', fontsize='small')
    else:
        df_growth = df.dropna(subset=['rpe_growth %']).sort_values(by='rpe_growth %', ascending=False).head(10)
        if not df_growth.empty:
            sns.barplot(
                data=df_growth,
                x='rpe_growth %',
                y='rule',
                hue='response',
                ax=axes[0, 1],
                palette='magma'
            )
            axes[0, 1].set_title('Відносний приріст RPE (%) — Альтернатива часовому')
            axes[0, 1].set_xlabel('RPE Growth (%)')
            axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='best', fontsize='small')
        else:
            axes[0, 1].text(0.5, 0.5, 'Немає часових даних та даних приросту', ha='center', va='center')


    df_ctor = df.dropna(subset=['delta_ctor %']).sort_values(by='delta_ctor %', ascending=False)
    if not df_ctor.empty:
        sns.barplot(
            data=df_ctor,
            x='delta_ctor %',
            y='rule',
            hue='response',
            ax=axes[1, 1],
            palette='icefire'
        )
        axes[1, 1].set_title('Зміна Click-to-Open Rate (Якість кліків)')
        axes[1, 1].set_xlabel('Delta CTOR (%)')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='best', fontsize='small')
    else:
        axes[1, 1].text(0.5, 0.5, 'Немає даних для Delta CTOR', ha='center', va='center')

    plt.tight_layout()
    st.pyplot(fig)


def generate_gemini_summary(ai_client, prompt_text):
    """
     Підключення до Gemini API для генерації звітів
     """
    if not ai_client:
        return "**Аналітика ШІ недоступна:** Будь ласка, додайте ваш 'GEMINI_API_KEY' у змінні оточення."
    
    # Спроба зробити запит до основної моделі
    try:
        response = ai_client.models.generate_content(
            model='gemini-2.5-flash-lite',
            contents=prompt_text,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=2000
            )
        )
        return response.text
    except Exception as primary_error:
        error_msg = str(primary_error)
        
        # Перевантаження основної моделі
        if "503" in error_msg or "high demand" in error_msg.lower():
            try:
                response_fallback = ai_client.models.generate_content(
                    model='gemini-1.5-flash-lite', 
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        max_output_tokens=2000
                    )
                )
                return f"*Основний сервер перевантажений. Звіт згенеровано резервною моделлю.*\n\n{response_fallback.text}"
            except Exception as fallback_error:
                return f"Помилка обох моделей. Резервна також недоступна: {fallback_error}"
        return f"Помилка генерації звіту через Gemini API: {primary_error}"


def get_ai_monitoring_summary_real(ai_client, df_daily, selected_metric_col, selected_metric_label, slope):
    """
    Gemini-аналіз динаміки трендів та аномалій
    """
    trend_desc = "позитивний (зростання)" if slope > 0 else ("негативний (падіння)" if slope < 0 else "стабільний")
    
    anomalies = df_daily[df_daily['Anomaly'] != 'Норма'][['date', selected_metric_col, 'Anomaly']]
    anomalies_str = anomalies.to_string(index=False) if not anomalies.empty else "Критичних аномалій не виявлено."
    
    prompt = f"""
    Ти — провідний аналітик retention-маркетингу. Проаналізуй поведінку метрики '{selected_metric_label}'.
    Математичний аналіз зафіксував таку ситуацію:
    1. Загальний лінійний тренд періоду: {trend_desc} (коефіцієнт нахилу slope = {slope:.4f}).
    2. Виявлені системою критичні точки (Z-Score аномалії):
    {anomalies_str}
    
    Напиши лаконічне, але глибоке резюме (до 4-5 речень) українською мовою. 
    Поясни бізнес-мовою, що означають ці аномалії (якщо вони є), як реагувати команді маркетингу та на що звернути увагу. 
    Не використовуй технічні/математичні терміні на кшталт 'Z-Score' чи 'коефіцієнт slope' у фінальному тексті, говори мовою бізнес-рішень.
    """
    return generate_gemini_summary(ai_client, prompt)


def get_ai_ab_summary_real(ai_client, p_vals_df, group_name):
    """
    Gemini-аналіз результатів А/Б тестування
    """

    clean_data = p_vals_df[['rule', 'response', 'p_value', 'Потужність (1-β)', '95% Довірчий інтервал', 'status']]
    data_str = clean_data.to_string(index=False)
    
    prompt = f"""
    Ти — експерт зі статистичного аналізу продуктових експериментів та А/Б тестів.
    Перед тобою результати тестування комунікаційних правил для групи '{group_name}' (цільова метрика — Revenue від платних дій):
    
    {data_str}
    
    Проаналізуй ці дані та запиши структурований висновок українською мовою (до 150 слів):
    1. Які конкретно правила (rule + response) показали статус 'Стат. значущий ++' і їх точно треба впроваджувати на 100% користувачів.
    2. Які конкретно правила (rule + response) показали статус 'Стат. значущий ++', але впроваджувати їх не варто.
    3. Які правила є 'Випадковим шумом' або мають слабку 'Потужність', тому їх розгортати не можна (або треба продовжити тест).
    Дай чіткі бізнес-рекомендації для CRM-маркетологів. Пиши професійно, структуровано (маркованим списком), уникай загальних фраз.
    """
    return generate_gemini_summary(ai_client, prompt)

st.title("DATA APP")

AUTOMATIC_FILE_PATH = r"data\Tesk_Task___Mail_Retention.csv"
AUTOMATIC_FILE_PATH_ALT = r"data\Tesk_Task___Mail_Retention.csv.csv"

st.sidebar.header("Керування даними")

if os.path.exists(AUTOMATIC_FILE_PATH):
    st.sidebar.success("Датасет підключено!")
    df_raw = prepare_data(AUTOMATIC_FILE_PATH)
elif os.path.exists(AUTOMATIC_FILE_PATH_ALT):
    st.sidebar.success("Датасет підключено!")
    df_raw = prepare_data(AUTOMATIC_FILE_PATH_ALT)
else:
    st.sidebar.warning("Автоматичний шлях недоступний")
    uploaded_file = st.sidebar.file_uploader("Завантажте файл вручну:", type=["csv"])
    if uploaded_file is not None:
        df_raw = prepare_data(uploaded_file)
    else:
        df_raw = None

if df_raw is not None:
    user_segment = st.sidebar.selectbox("Сегмент користувачів", ["Всі користувачі", "Тільки Покупці (Buyers)"])
    df_filtered = df_raw.copy() if user_segment == "Всі користувачі" else df_raw[df_raw['buyer'] == 1].copy()
    tab1, tab2 = st.tabs(["Динамічний Моніторинг", "А/Б Тестування та Аналіз"])
    
    with tab1: # Моніторинг
        st.header("Моніторинг ключових метрик у динаміці")
        
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            metric_options = {
                'Відправлено листів (Sent)': 'delivery_id',
                'Відкриття (Opens)': 'is_open',
                'Кліки (Clicks)': 'is_click',
                'Платні дії (Paid Spends)': 'paid_spend',
                'Сума витрачених кредитів (Revenue)': 'not_free_credits',
                'Open Rate (%)': 'open_rate',
                'CTR (%)': 'ctr',
                'CTOR (%)': 'ctor',
                'RPE': 'rpe'
            }
            selected_metric_label = st.selectbox("Оберіть метрику для трекінгу", list(metric_options.keys()))
            selected_metric_col = metric_options[selected_metric_label]
        
        with col_m2:
            min_date = df_filtered['date'].min()
            max_date = df_filtered['date'].max()
            date_range = st.date_input("Оберіть часовий проміжок", [min_date, max_date], min_value=min_date, max_value=max_date)
            
        if len(date_range) == 2:
            start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
            df_time_slice = df_filtered[(df_filtered['date'] >= start_date) & (df_filtered['date'] <= end_date)].copy()

            df_daily = df_time_slice.groupby('date').agg(
                sent=('delivery_id', 'count'),
                opens=('is_open', 'sum'),
                clicks=('is_click', 'sum'),
                paid_spends=('paid_spend', 'sum'),
                revenue=('not_free_credits', 'sum'),
                total_paid=('total_credits', 'sum')
            ).reset_index()

            df_daily['open_rate'] = np.where(df_daily['sent'] > 0, (df_daily['opens'] / df_daily['sent']) * 100, 0)
            df_daily['ctr'] = np.where(df_daily['sent'] > 0, (df_daily['clicks'] / df_daily['sent']) * 100, 0)
            df_daily['ctor'] = np.where(df_daily['opens'] > 0, (df_daily['clicks'] / df_daily['opens']) * 100, 0)
            df_daily['rpe'] = round(df_daily['total_paid'] / df_daily['sent'], 2) 
            
            mapping_to_agg = {
                'delivery_id': 'sent', 'is_open': 'opens',
                'is_click': 'clicks', 'paid_spend': 'paid_spends',
                'not_free_credits': 'revenue', 'open_rate': 'open_rate',
                'ctr': 'ctr', 'ctor': 'ctor', 'rpe': 'rpe'
            }
            target_col = mapping_to_agg[selected_metric_col]
            df_daily = df_daily.sort_values(by='date').reset_index(drop=True)
            
            if not df_daily.empty and len(df_daily) > 2:
                window = min(7, len(df_daily))
                df_daily['rolling_mean'] = df_daily[target_col].rolling(window=window, min_periods=1).mean()
                df_daily['rolling_std'] = df_daily[target_col].rolling(window=window, min_periods=1).std().fillna(0)
                
                # Обчислення Z-Score для виявлення аномалій
                df_daily['z_score'] = np.where(
                    df_daily['rolling_std'] > 0, 
                    (df_daily[target_col] - df_daily['rolling_mean']) / df_daily['rolling_std'], 
                    0
                )
                # Посилена чутливість для відсоткових конверсій (поріг падіння -1.5)
                df_daily['Anomaly'] = np.where(df_daily['z_score'] < -1.5, 'Падіння', np.where(df_daily['z_score'] > 2.0, 'Зростання', 'Норма'))
                x_idx = np.arange(len(df_daily))
                slope, intercept, r_value, p_value_trend, std_err = stats.linregress(x_idx, df_daily[target_col])
                df_daily['trend_line'] = slope * x_idx + intercept
                fig_mon = go.Figure()
                fig_mon.add_trace(go.Scatter(x=df_daily["date"], y=df_daily[target_col], mode='lines+markers', name=selected_metric_label, line=dict(color='#1f77b4', width=2.5)))                
                # Відображення аномальних падінь
                df_drops = df_daily[df_daily['Anomaly'] == 'Падіння']
                fig_mon.add_trace(go.Scatter(x=df_drops["date"], y=df_drops[target_col], mode='markers', name='Критичне падіння', marker=dict(color='red', size=11, symbol='circle-x')))
                # Відображення аномальних зростань
                df_spikes = df_daily[df_daily['Anomaly'] == 'Зростання']
                fig_mon.add_trace(go.Scatter(x=df_spikes["date"], y=df_spikes[target_col], mode='markers', name='Критичне зростання', marker=dict(color='green', size=11, symbol='circle-open')))
                
                y_format = ".2f" if "%" in selected_metric_label or "Revenue" in selected_metric_label else ".2f"
                if "%" in selected_metric_label:
                    fig_mon.update_layout(yaxis=dict(ticksuffix="%"))
                
                fig_mon.update_layout(
                    title=f"Динаміка та інтелектуальний аналіз тренду для: {selected_metric_label}",
                    xaxis_title="Дата",
                    yaxis_title="Значення показника",
                    hovermode="x unified"
                )
                st.plotly_chart(fig_mon, width='stretch')
                
                # Виклик аналітики від Google Gemini
                with st.spinner("Gemini аналізує графік динаміки..."):
                    ai_report = get_ai_monitoring_summary_real(
                                                                ai_client=ai_client, 
                                                                df_daily=df_daily, 
                                                                selected_metric_col=target_col,        
                                                                selected_metric_label=selected_metric_label, 
                                                                slope=slope
                                                            )
                st.info(f"### Звіт від Gemini\n\n{ai_report}")
            else:
                st.warning("Недостатньо історичних точок даних за обраний період.")

    with tab2: # АБ аналіз
        st.header("Результати експериментів та оцінка значущості")
        selected_group = st.selectbox("Оберіть експериментальну групу", ['group_1', 'group_2', 'group_3', 'group_4'])
        
        df_analysis = analysis(df_filtered, selected_group)
        df_deltas = test_delta(df_analysis, selected_group)
        alpha_value = 0.05
        df_p_vals = get_stats(df_filtered, selected_group, alpha=alpha_value)

        df_p_vals['sort_order'] = df_p_vals['status'].apply(
            lambda x: 0 if "Стат. значущий" in str(x) else (1 if "Випадковий шум" in str(x) else 2)
        )
        df_p_vals = df_p_vals.sort_values(by=['sort_order', 'rule', 'response']).reset_index(drop=True)
        df_p_vals_clean = df_p_vals.drop(columns=['sort_order'])

        st.subheader("1. Бізнес-метрики та дельти змін")
        st.dataframe(
            df_deltas, 
            width='stretch',
            column_config={
                "delta_rpe": st.column_config.NumberColumn("Δ RPE", format="%.2f"),
                "rpe_growth %": st.column_config.NumberColumn("Приріст RPE %", format="%.2f%%"),
                "delta_or %": st.column_config.NumberColumn("Δ Open Rate", format="%.2f%%"),
                "delta_ctor %": st.column_config.NumberColumn("Δ CTOR", format="%.2f%%")
            }
        )

        st.subheader("2.Таблиця статистичних індикаторів")
        st.markdown(f"Розраховано математичний апарат тесту для рівня довіри **{100 - alpha_value*100}%**.")
        
   
        mixed_cols = ['p_value', 't-statistic', 'Критичне t', 'Потужність (1-β)', '95% Довірчий інтервал']
        for col in mixed_cols:
            if col in df_p_vals_clean.columns:
                df_p_vals_clean[col] = df_p_vals_clean[col].astype(str)
        st.dataframe(
            df_p_vals_clean,
            width='stretch',
            column_config={
                "rule": st.column_config.TextColumn("Правило (Rule)"),
                "response": st.column_config.TextColumn("Тип відповіді"),
                "alpha (Порог)": st.column_config.NumberColumn("Рівень α", format="%.3f"),
                "p_value": st.column_config.TextColumn("p-value"),
                "t-statistic": st.column_config.TextColumn("Розраховане t"),
                "Критичне t": st.column_config.TextColumn("Критичне t (Межа)"),
                "Потужність (1-β)": st.column_config.TextColumn("Потужність (1-β)", help="Імовірність помітити реальний ефект. Бажано > 80%"),
                "95% Довірчий інтервал": st.column_config.TextColumn("Довірчий інтервал для Δ", help="Якщо інтервал містить 0 — ефект хиткий"),
                "status": st.column_config.TextColumn("Статистичний статус")
            }
        )
        
        # Виклик аналітики від Google Gemini
        with st.spinner("Gemini аналізує дані..."):
            ai_report = get_ai_ab_summary_real(
                                                ai_client=ai_client, 
                                                p_vals_df=df_p_vals_clean, 
                                                group_name=selected_group
                                                )
        st.info(f"### Звіт від Gemini\n\n{ai_report}")
        plots(df_deltas)

