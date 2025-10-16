# simualcion_app.py
# Aplicación completa: Simulación Computacional - GUI con Tkinter
# Requisitos:
#   - PRNG propio (LCG) y opciones de semilla
#   - Generación de distribuciones (Binomial, Poisson, Uniforme, Exponencial, Normal)
#   - Visualización en GUI + exportación a archivo .txt
#   - Pruebas de ajuste: Kolmogorov-Smirnov y Chi-cuadrado
#   - Entrada manual y carga desde archivo
#   - Monte Carlo: Estimación de π y Monte Carlo para integrar f(x) (ejemplo x^2)
#
# Dependencias: numpy, scipy, matplotlib
# pip install numpy scipy matplotlib

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import scipy.stats as stats
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import time
import os
import math
import csv
from functools import partial
import sys

# -------------------------------
# PRNG propio: LCG (Linear Congruential Generator)
# -------------------------------
class LCG:
    def __init__(self, seed=None):
        # si seed es None, usamos tiempo actual
        if seed is None:
            seed = int(time.time()) & 0xFFFFFFFF
        self.m = 2**32
        # parámetros estándar (Numerical Recipes / MSVC-style)
        self.a = 1664525
        self.c = 1013904223
        self.state = int(seed) % self.m

    def rand(self):
        """Devuelve un float en [0,1)"""
        self.state = (self.a * self.state + self.c) % self.m
        return self.state / self.m

    def randint(self, low, high):
        """Entero en [low, high] incluido"""
        r = int(self.rand() * (high - low + 1))
        return low + r

# -------------------------------
# Generadores de distribuciones usando LCG
# -------------------------------
def gen_uniform(lcg, n, a=0.0, b=1.0):
    return np.array([a + (b - a) * lcg.rand() for _ in range(n)])

def gen_exponential(lcg, n, scale=1.0):
    # inversa: -scale * ln(1-U)
    vals = []
    for _ in range(n):
        u = lcg.rand()
        # proteger de u == 0
        if u == 0:
            u = 1e-16
        vals.append(-scale * math.log(1.0 - u))
    return np.array(vals)

def gen_normal_boxmuller(lcg, n, mu=0.0, sigma=1.0):
    vals = []
    # generar en pares
    pairs = (n + 1) // 2
    for _ in range(pairs):
        u1 = lcg.rand()
        u2 = lcg.rand()
        if u1 <= 0:
            u1 = 1e-16
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        z0 = r * math.cos(theta)
        z1 = r * math.sin(theta)
        vals.append(mu + sigma * z0)
        vals.append(mu + sigma * z1)
    return np.array(vals[:n])

def gen_binomial(lcg, n, trials=10, p=0.5):
    # suma de Bernoulli trials veces por cada muestra
    out = []
    for _ in range(n):
        s = 0
        for _t in range(trials):
            if lcg.rand() < p:
                s += 1
        out.append(s)
    return np.array(out)

def gen_poisson_knuth(lcg, n, lam=3.0):
    out = []
    for _ in range(n):
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while True:
            k += 1
            p *= lcg.rand()
            if p <= L:
                break
        out.append(k - 1)
    return np.array(out)

# -------------------------------
# Utilidades: validación, I/O y visualización
# -------------------------------
def safe_int(s, default=None):
    try:
        return int(s)
    except Exception:
        return default

def safe_float(s, default=None):
    try:
        return float(s)
    except Exception:
        return default

def save_array_to_txt(arr, path):
    try:
        np.savetxt(path, arr, fmt="%.6g")
        return True, ""
    except Exception as e:
        return False, str(e)

def load_array_from_txt(path):
    try:
        arr = np.loadtxt(path)
        arr = np.atleast_1d(arr)
        return True, arr
    except Exception as e:
        return False, str(e)

def parse_manual_input(text):
    # aceptar valores separados por comas, espacios, punto y coma o saltos de linea
    try:
        parts = []
        for token in text.replace(';', ' ').replace(',', ' ').split():
            parts.append(float(token))
        return True, np.array(parts)
    except Exception as e:
        return False, str(e)

# -------------------------------
# Prueba Chi-cuadrado (general)
# -------------------------------
def chi_square_test_continuous(datos, cdf_func, params, bins=10):
    """
    datos: numpy array
    cdf_func: función cdf(x, *params)
    params: tuple de parámetros para cdf_func
    bins: número de bins
    Retorna: estadístico, p-valor, tabla (bins, obs, exp)
    """
    n = len(datos)
    counts, edges = np.histogram(datos, bins=bins)
    obs = counts
    exp = []
    for i in range(len(edges)-1):
        p = cdf_func(edges[i+1], *params) - cdf_func(edges[i], *params)
        exp.append(p * n)
    exp = np.array(exp)
    # evitar esperadas 0
    mask = exp > 0
    if mask.sum() == 0:
        return None, None, (edges, obs, exp)
    # chi2
    chi2 = ((obs[mask] - exp[mask])**2 / exp[mask]).sum()
    df = mask.sum() - 1 - 0  # si parámetros fueron estimados, df reduce; acá dejamos a usuario decidir
    p = 1 - stats.chi2.cdf(chi2, df) if df > 0 else None
    return chi2, p, (edges, obs, exp)

def chi_square_test_discrete(obs_vals, pmf_func, params):
    """
    obs_vals: dict value->count or two arrays values,counts
    pmf_func: pmf(x, *params)
    params: tuple
    """
    if isinstance(obs_vals, dict):
        values = np.array(list(obs_vals.keys()))
        obs = np.array(list(obs_vals.values()))
    else:
        values, obs = obs_vals
    n = obs.sum()
    exp = np.array([pmf_func(v, *params) * n for v in values])
    mask = exp > 0
    if mask.sum() == 0:
        return None, None, (values, obs, exp)
    chi2 = ((obs[mask] - exp[mask])**2 / exp[mask]).sum()
    df = mask.sum() - 1 - 0
    p = 1 - stats.chi2.cdf(chi2, df) if df > 0 else None
    return chi2, p, (values, obs, exp)

# -------------------------------
# Interfaz principal
# -------------------------------
class SimulacionComputacionalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulación Computacional - Proyecto Parcial")
        self.root.geometry("1150x730")
        self.root.configure(bg="#f5f5f5")
        # iconify on mac: no change here
        self.lcg = LCG()  # instancia por defecto
        self.current_data = None  # datos generados o cargados (numpy array)

        # estilos básicos ttk
        self.style = ttk.Style()
        try:
            self.style.theme_use('clam')
        except Exception:
            pass
        self.style.configure("TButton", font=("Arial", 11), padding=6)
        self.style.configure("TLabel", font=("Arial", 11))
        self.style.configure("Header.TLabel", font=("Arial", 18, "bold"))
        self.style.configure("Emph.TLabel", font=("Arial", 12, "bold"))

        # barra superior con título y botones rápidos
        top_frame = tk.Frame(self.root, bg="#0b5ea8", height=70)
        top_frame.pack(fill="x")
        title = tk.Label(top_frame, text="📊 Simulación Computacional", bg="#0b5ea8", fg="white",
                         font=("Helvetica", 20, "bold"), pady=12)
        title.pack(side="left", padx=14)

        # quick buttons in top right
        right_top = tk.Frame(top_frame, bg="#0b5ea8")
        right_top.pack(side="right", padx=12)
        ttk.Button(right_top, text="📘 DOCUMENTACIÓN", command=self.documentacion_popup).pack(side="right", padx=6)
        ttk.Button(right_top, text="Salir", command=self.root.quit).pack(side="right", padx=6)

        self.main_menu()

    # -------------------------------
    # Menú principal
    # -------------------------------
    def main_menu(self):
        self.clear_frame()
        header = tk.Label(self.root, text="Menú principal", font=("Arial", 18, "bold"), bg="#f5f5f5")
        header.pack(pady=12)

        opciones = [
            ("1. Generación de Variables Aleatorias", self.generacion_variables),
            ("2. Prueba de Ajuste de Distribuciones", self.prueba_ajuste),
            ("3. Método de Monte Carlo", self.metodo_montecarlo),
            ("📘 DOCUMENTACIÓN", self.documentacion),
            ("Salir", self.root.quit)
        ]

        frame_btns = tk.Frame(self.root, bg="#f5f5f5")
        frame_btns.pack(pady=10)
        for texto, comando in opciones:
            b = tk.Button(frame_btns, text=texto, font=("Arial", 12), width=36,
                          command=comando, bg="#007acc", fg="white", activebackground="#005f99")
            b.pack(pady=8)

    # -------------------------------
    # Limpiar pantalla
    # -------------------------------
    def clear_frame(self):
        for widget in self.root.winfo_children():
            # conservar top_frame (barra superior)
            if isinstance(widget, tk.Frame) and widget.winfo_height() == 70 and widget.winfo_children():
                # heuristic: top frame created in __init__, skip it
                continue
            try:
                widget.destroy()
            except Exception:
                pass

    # -------------------------------
    # 1) Generación de Variables Aleatorias
    # -------------------------------
    def generacion_variables(self):
        self.clear_frame()
        tk.Label(self.root, text="Generación de Variables Aleatorias",
                 font=("Arial", 14, "bold"), bg="#f5f5f5").pack(pady=10)

        frame = tk.Frame(self.root, bg="#f5f5f5")
        frame.pack(pady=5, fill="x")

        # Distribución
        tk.Label(frame, text="Seleccione distribución:", bg="#f5f5f5").grid(row=0, column=0, sticky="w")
        distribucion = ttk.Combobox(frame, values=["Binomial", "Poisson", "Uniforme", "Exponencial", "Normal"], state="readonly", width=18)
        distribucion.grid(row=0, column=1, sticky="w", padx=6, pady=3)
        distribucion.set("Normal")

        # Semilla
        tk.Label(frame, text="Semilla (opcional, entero):", bg="#f5f5f5").grid(row=1, column=0, sticky="w")
        semilla_entry = tk.Entry(frame)
        semilla_entry.grid(row=1, column=1, sticky="w", padx=6, pady=3)

        # Modo semilla (usuario/automática)
        seed_mode_var = tk.StringVar(value="auto")
        tk.Radiobutton(frame, text="Automática", variable=seed_mode_var, value="auto", bg="#f5f5f5").grid(row=1, column=2, padx=6)
        tk.Radiobutton(frame, text="Usuario", variable=seed_mode_var, value="user", bg="#f5f5f5").grid(row=1, column=3, padx=6)

        # Cantidad
        tk.Label(frame, text="Cantidad de datos (n):", bg="#f5f5f5").grid(row=2, column=0, sticky="w")
        cantidad_entry = tk.Entry(frame)
        cantidad_entry.grid(row=2, column=1, sticky="w", padx=6, pady=3)
        cantidad_entry.insert(0, "100")

        # Parámetros específicos
        params_frame = tk.LabelFrame(self.root, text="Parámetros (opcional según distribución)")
        params_frame.pack(pady=6, fill="x")

        # Binomial params
        tk.Label(params_frame, text="Binomial: trials (int), p (0..1)").grid(row=0, column=0, sticky="w", padx=6)
        trials_entry = tk.Entry(params_frame, width=8); trials_entry.grid(row=0, column=1, padx=6); trials_entry.insert(0, "10")
        p_entry = tk.Entry(params_frame, width=8); p_entry.grid(row=0, column=2, padx=6); p_entry.insert(0, "0.5")

        # Poisson params
        tk.Label(params_frame, text="Poisson: λ (lambda)").grid(row=1, column=0, sticky="w", padx=6)
        lam_entry = tk.Entry(params_frame, width=8); lam_entry.grid(row=1, column=1, padx=6); lam_entry.insert(0, "3.0")

        # Uniform params
        tk.Label(params_frame, text="Uniforme: a, b").grid(row=2, column=0, sticky="w", padx=6)
        uni_a = tk.Entry(params_frame, width=8); uni_a.grid(row=2, column=1, padx=6); uni_a.insert(0, "0.0")
        uni_b = tk.Entry(params_frame, width=8); uni_b.grid(row=2, column=2, padx=6); uni_b.insert(0, "1.0")

        # Exponencial params
        tk.Label(params_frame, text="Exponencial: scale (media)").grid(row=3, column=0, sticky="w", padx=6)
        exp_scale = tk.Entry(params_frame, width=8); exp_scale.grid(row=3, column=1, padx=6); exp_scale.insert(0, "1.0")

        # Normal params
        tk.Label(params_frame, text="Normal: mu, sigma").grid(row=4, column=0, sticky="w", padx=6)
        norm_mu = tk.Entry(params_frame, width=8); norm_mu.grid(row=4, column=1, padx=6); norm_mu.insert(0, "0.0")
        norm_sigma = tk.Entry(params_frame, width=8); norm_sigma.grid(row=4, column=2, padx=6); norm_sigma.insert(0, "1.0")

        # Área para gráficos y vistas
        display_frame = tk.Frame(self.root, bg="#f5f5f5")
        display_frame.pack(fill="both", expand=True, padx=6, pady=6)

        left_display = tk.Frame(display_frame, bg="#f5f5f5")
        left_display.pack(side="left", fill="both", expand=True)

        right_display = tk.Frame(display_frame, width=340, bg="#f5f5f5")
        right_display.pack(side="right", fill="y")

        # Canvas para Matplotlib
        fig = plt.Figure(figsize=(7,4))
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=left_display)
        canvas.get_tk_widget().pack(fill="both", expand=True)

        # Treeview para ver datos y resumen
        tree = ttk.Treeview(right_display, columns=("index","value"), show="headings", height=12)
        tree.heading("index", text="Index")
        tree.heading("value", text="Valor")
        tree.column("index", width=60, anchor="center")
        tree.column("value", width=240, anchor="center")
        tree.pack(pady=6)

        stats_text = tk.Text(right_display, height=10, width=44)
        stats_text.pack(pady=6)

        # Botones: generar, exportar
        def generar():
            # Validación de cantidad
            n = safe_int(cantidad_entry.get(), None)
            if n is None or n <= 0:
                messagebox.showerror("Error", "Ingrese una cantidad válida (>0).")
                return

            # Semilla
            seed_mode = seed_mode_var.get()
            if seed_mode == "user":
                s_raw = semilla_entry.get().strip()
                if s_raw == "":
                    messagebox.showerror("Error", "Ha seleccionado semilla de usuario, ingrese un entero.")
                    return
                seed_val = safe_int(s_raw, None)
                if seed_val is None:
                    messagebox.showerror("Error", "Semilla inválida. Debe ser un entero.")
                    return
                lcg = LCG(seed_val)
            else:
                # automática basada en tiempo (pero aún con LCG)
                lcg = LCG(int(time.time()) & 0xFFFFFFFF)

            # seleccionar distribución y parámetros
            dist = distribucion.get()
            if dist == "":
                messagebox.showerror("Error", "Seleccione una distribución.")
                return

            try:
                if dist == "Binomial":
                    trials = safe_int(trials_entry.get(), None)
                    p = safe_float(p_entry.get(), None)
                    if trials is None or trials <= 0:
                        messagebox.showerror("Error", "Trials inválido para Binomial.")
                        return
                    if p is None or not (0 <= p <= 1):
                        messagebox.showerror("Error", "p inválido (0..1).")
                        return
                    datos = gen_binomial(lcg, n, trials=trials, p=p)

                elif dist == "Poisson":
                    lam = safe_float(lam_entry.get(), None)
                    if lam is None or lam <= 0:
                        messagebox.showerror("Error", "λ inválido para Poisson.")
                        return
                    datos = gen_poisson_knuth(lcg, n, lam=lam)

                elif dist == "Uniforme":
                    a = safe_float(uni_a.get(), None)
                    b = safe_float(uni_b.get(), None)
                    if a is None or b is None or b <= a:
                        messagebox.showerror("Error", "Parametros inválidos para Uniforme (a < b).")
                        return
                    datos = gen_uniform(lcg, n, a=a, b=b)

                elif dist == "Exponencial":
                    scale = safe_float(exp_scale.get(), None)
                    if scale is None or scale <= 0:
                        messagebox.showerror("Error", "scale inválido para Exponencial.")
                        return
                    datos = gen_exponential(lcg, n, scale=scale)

                elif dist == "Normal":
                    mu = safe_float(norm_mu.get(), None)
                    sigma = safe_float(norm_sigma.get(), None)
                    if mu is None or sigma is None or sigma <= 0:
                        messagebox.showerror("Error", "Parámetros inválidos para Normal.")
                        return
                    datos = gen_normal_boxmuller(lcg, n, mu=mu, sigma=sigma)

                else:
                    messagebox.showerror("Error", "Distribución no implementada.")
                    return
            except Exception as e:
                messagebox.showerror("Error", f"Error al generar: {e}")
                return

            # Guardar en memoria y mostrar en Treeview
            self.current_data = datos
            for i in tree.get_children():
                tree.delete(i)
            for i, val in enumerate(datos[:1000]):  # limitar mostrar 1000 por UI
                tree.insert("", "end", values=(i, float(val)))

            # Mostrar estadísticos
            stats_text.delete("1.0", tk.END)
            stats_text.insert(tk.END, f"N = {len(datos)}\n")
            stats_text.insert(tk.END, f"Media = {np.mean(datos):.6g}\n")
            stats_text.insert(tk.END, f"Mediana = {np.median(datos):.6g}\n")
            stats_text.insert(tk.END, f"Desv. estándar = {np.std(datos, ddof=1):.6g}\n")
            stats_text.insert(tk.END, f"Min = {np.min(datos):.6g}\n")
            stats_text.insert(tk.END, f"Max = {np.max(datos):.6g}\n")

            # Graficar: histograma + (si aplica) función teórica
            ax.clear()
            ax.hist(datos, bins=30, density=False, alpha=0.75, edgecolor='black')
            ax.set_title(f"Histograma - {dist}")
            ax.set_xlabel("Valor")
            ax.set_ylabel("Frecuencia")

            # superponer pdf (si continua)
            xs = None
            if dist in ("Uniforme", "Exponencial", "Normal"):
                xs = np.linspace(np.min(datos), np.max(datos), 300)
                if dist == "Uniforme":
                    a = float(uni_a.get()); b = float(uni_b.get())
                    pdf = np.array([1.0 / (b - a) if (a <= x <= b) else 0.0 for x in xs])
                elif dist == "Exponencial":
                    scale = float(exp_scale.get())
                    pdf = stats.expon.pdf(xs, loc=0, scale=scale)
                elif dist == "Normal":
                    mu = float(norm_mu.get()); sigma = float(norm_sigma.get())
                    pdf = stats.norm.pdf(xs, loc=mu, scale=sigma)
                if xs is not None:
                    counts, bins = np.histogram(datos, bins=30)
                    bin_width = bins[1] - bins[0]
                    ax.plot(xs, pdf * len(datos) * bin_width, linestyle='--', linewidth=2)
            canvas.draw()

            # preguntar guardar automáticamente
            if messagebox.askyesno("Guardar datos", "¿Desea guardar los datos generados en un archivo .txt?"):
                ruta = filedialog.asksaveasfilename(defaultextension=".txt",
                                                   filetypes=[("Archivo de texto", "*.txt")],
                                                   title="Guardar datos generados")
                if ruta:
                    ok, err = save_array_to_txt(datos, ruta)
                    if not ok:
                        messagebox.showerror("Error al guardar", err)
                    else:
                        messagebox.showinfo("Éxito", f"Datos guardados en {ruta}")

        btn_frame = tk.Frame(self.root, bg="#f5f5f5")
        btn_frame.pack(side="top", pady=10)  # 👈 se mueve hacia arriba con menos espacio   

        tk.Button(btn_frame, text="Generar", command=generar, bg="#28a745", fg="white", width=16).pack(side="left", padx=8)
        tk.Button(btn_frame, text="Exportar datos actuales", command=self.export_current_data, bg="#6c757d", fg="white", width=20).pack(side="left", padx=8)
        tk.Button(btn_frame, text="Volver", command=self.main_menu, width=12).pack(side="left", padx=8)


    def export_current_data(self):
        if self.current_data is None:
            messagebox.showwarning("Atención", "No hay datos para exportar.")
            return
        ruta = filedialog.asksaveasfilename(defaultextension=".txt",
                                           filetypes=[("Archivo de texto", "*.txt")],
                                           title="Exportar datos actuales")
        if not ruta:
            return
        ok, err = save_array_to_txt(self.current_data, ruta)
        if not ok:
            messagebox.showerror("Error al guardar", err)
        else:
            messagebox.showinfo("Éxito", f"Datos guardados en {ruta}")

    # -------------------------------
    # 2) Prueba de ajuste de distribuciones
    # -------------------------------
    def prueba_ajuste(self):
        self.clear_frame()
        tk.Label(self.root, text="Prueba de Ajuste de Distribuciones",
                 font=("Arial", 14, "bold"), bg="#f5f5f5").pack(pady=10)

        frame_top = tk.Frame(self.root, bg="#f5f5f5")
        frame_top.pack(fill="x", padx=6)

        # Cargar archivo
        tk.Button(frame_top, text="Cargar datos desde archivo", command=self.cargar_datos_archivo, bg="#28a745", fg="white").pack(side="left", padx=6)
        tk.Button(frame_top, text="Pegar/Ingresar datos manualmente", command=self.ingresar_datos_manual, bg="#17a2b8", fg="white").pack(side="left", padx=6)
        tk.Button(frame_top, text="Usar datos generados (actuales)", command=self.usar_datos_actuales, bg="#6f42c1", fg="white").pack(side="left", padx=6)
        tk.Button(frame_top, text="Volver", command=self.main_menu, bg="#6c757d", fg="white").pack(side="right", padx=6)

        # Selección de distribuciones a probar
        frame_mid = tk.Frame(self.root, bg="#f5f5f5")
        frame_mid.pack(fill="x", padx=6, pady=6)

        tk.Label(frame_mid, text="Seleccione distribución a probar:", bg="#f5f5f5").grid(row=0, column=0, sticky="w")
        distribuciones = ttk.Combobox(frame_mid, values=["Normal", "Exponencial", "Uniforme", "Poisson", "Binomial"], state="readonly", width=18)
        distribuciones.grid(row=0, column=1, padx=6)
        distribuciones.set("Normal")

        # Parámetros opcionales (si los ingresa el usuario)
        tk.Label(frame_mid, text="Parámetros (si se dejan vacíos se estiman):", bg="#f5f5f5").grid(row=1, column=0, sticky="w")
        param_entry = tk.Entry(frame_mid, width=40)
        param_entry.grid(row=1, column=1, padx=6)
        param_entry.insert(0, "")  # formato: mu=0 sigma=1  o lambda=3  o a=0 b=1  o trials=10 p=0.5

        # Botón ejecutar prueba
        tk.Button(frame_mid, text="Ejecutar prueba", command=lambda: self.ejecutar_prueba(distribuciones.get(), param_entry.get())).grid(row=0, column=2, padx=6, rowspan=2)

        # Área: gráfico y tabla
        display = tk.Frame(self.root, bg="#f5f5f5")
        display.pack(fill="both", expand=True, padx=6, pady=6)

        # Izquierda: figura
        left = tk.Frame(display, bg="#f5f5f5")
        left.pack(side="left", fill="both", expand=True)
        fig = plt.Figure(figsize=(7,5))
        self.ax_pa = fig.add_subplot(111)
        self.canvas_pa = FigureCanvasTkAgg(fig, master=left)
        self.canvas_pa.get_tk_widget().pack(fill="both", expand=True)

        # Derecha: resultados (Treeview) y texto
        right = tk.Frame(display, width=340, bg="#f5f5f5")
        right.pack(side="right", fill="y")
        self.tree_result = ttk.Treeview(right, columns=("stat","p","conclusion"), show="headings")
        self.tree_result.heading("stat", text="Estadístico")
        self.tree_result.heading("p", text="P-valor")
        self.tree_result.heading("conclusion", text="Conclusión")
        self.tree_result.pack(pady=6, fill="x")

        self.detail_text = tk.Text(right, width=44, height=20)
        self.detail_text.pack(pady=6)

    def cargar_datos_archivo(self):
        ruta = filedialog.askopenfilename(filetypes=[("Archivo de texto", "*.txt"), ("CSV", "*.csv"), ("Todos", "*.*")])
        if not ruta:
            return
        ok, res = load_array_from_txt(ruta)
        if not ok:
            messagebox.showerror("Error", f"No se pudo leer el archivo: {res}")
            return
        self.current_data = np.array(res, dtype=float)
        messagebox.showinfo("Éxito", f"Datos cargados desde {os.path.basename(ruta)}. N = {len(self.current_data)}")

    def ingresar_datos_manual(self):
        # ventana para pegar/ingresar
        win = tk.Toplevel(self.root)
        win.title("Ingresar datos manualmente")
        win.geometry("600x360")
        tk.Label(win, text="Ingrese valores separados por comas, espacios o saltos de línea:").pack(pady=6)
        txt = tk.Text(win, height=12)
        txt.pack(fill="both", expand=True, padx=6, pady=6)
        def procesar():
            text = txt.get("1.0", tk.END)
            ok, res = parse_manual_input(text)
            if not ok:
                messagebox.showerror("Error", f"No se pudo parsear: {res}")
                return
            self.current_data = np.array(res, dtype=float)
            messagebox.showinfo("Éxito", f"Datos ingresados. N = {len(self.current_data)}")
            win.destroy()
        tk.Button(win, text="Aceptar", command=procesar, bg="#28a745", fg="white").pack(pady=6)

    def usar_datos_actuales(self):
        if self.current_data is None:
            messagebox.showwarning("Atención", "No hay datos generados o cargados.")
            return
        messagebox.showinfo("Atención", f"Usando datos actuales. N = {len(self.current_data)}")

    def ejecutar_prueba(self, dist_name, params_text):
        if self.current_data is None:
            messagebox.showerror("Error", "No hay datos (cargue o genere datos primero).")
            return
        datos = np.array(self.current_data, dtype=float)
        n = len(datos)
        self.tree_result.delete(*self.tree_result.get_children())
        self.detail_text.delete("1.0", tk.END)
        self.ax_pa.clear()

        # parsear parámetros simples del texto: formato clave=valor separado por espacios
        params = {}
        if params_text.strip():
            try:
                parts = params_text.strip().split()
                for p in parts:
                    if "=" in p:
                        k,v = p.split("=",1)
                        params[k.strip()] = float(v)
            except Exception:
                messagebox.showwarning("Aviso", "No se pudieron parsear todos los parámetros; algunos se estimarán.")

        # Ejecutar pruebas
        xs = np.linspace(np.min(datos), np.max(datos), 300)

        try:
            if dist_name == "Normal":
                mu = params.get("mu", np.mean(datos))
                sigma = params.get("sigma", np.std(datos, ddof=0))
                # KS
                stat, p = stats.kstest(datos, 'norm', args=(mu, sigma))
                conclusion = "No se rechaza H0" if p > 0.05 else "Se rechaza H0"
                # Chi-cuadrado
                chi2, pchi, tabla = chi_square_test_continuous(datos, stats.norm.cdf, (mu, sigma), bins=10)
                # graficar
                pdf = stats.norm.pdf(xs, loc=mu, scale=sigma)
                self.ax_pa.hist(datos, bins=30, density=True, alpha=0.6, edgecolor='black')
                self.ax_pa.plot(xs, pdf, linestyle='--', linewidth=2)
                self.ax_pa.set_title(f"Normal: mu={mu:.4g}, sigma={sigma:.4g}")

                self.tree_result.insert("", "end", values=(f"{stat:.4g}", f"{p:.4g}", conclusion))
                self.detail_text.insert(tk.END, f"KS Normal: stat={stat:.6g}, p={p:.6g}\n")
                if chi2 is not None:
                    self.detail_text.insert(tk.END, f"Chi2 (binned): chi2={chi2:.6g}, p={pchi:.6g}\n")

            elif dist_name == "Exponencial":
                scale = params.get("scale", np.mean(datos))
                stat, p = stats.kstest(datos, 'expon', args=(0.0, scale))
                conclusion = "No se rechaza H0" if p > 0.05 else "Se rechaza H0"
                chi2, pchi, tabla = chi_square_test_continuous(datos, stats.expon.cdf, (0.0, scale), bins=10)
                pdf = stats.expon.pdf(xs, loc=0.0, scale=scale)
                self.ax_pa.hist(datos, bins=30, density=True, alpha=0.6, edgecolor='black')
                self.ax_pa.plot(xs, pdf, linestyle='--', linewidth=2)
                self.ax_pa.set_title(f"Exponencial: scale={scale:.4g}")
                self.tree_result.insert("", "end", values=(f"{stat:.4g}", f"{p:.4g}", conclusion))
                self.detail_text.insert(tk.END, f"KS Exponencial: stat={stat:.6g}, p={p:.6g}\n")
                if chi2 is not None:
                    self.detail_text.insert(tk.END, f"Chi2 (binned): chi2={chi2:.6g}, p={pchi:.6g}\n")

            elif dist_name == "Uniforme":
                a = params.get("a", np.min(datos))
                b = params.get("b", np.max(datos))
                stat, p = stats.kstest(datos, 'uniform', args=(a, b - a))
                conclusion = "No se rechaza H0" if p > 0.05 else "Se rechaza H0"
                chi2, pchi, tabla = chi_square_test_continuous(datos, stats.uniform.cdf, (a, b - a), bins=10)
                pdf = stats.uniform.pdf(xs, loc=a, scale=(b-a))
                self.ax_pa.hist(datos, bins=30, density=True, alpha=0.6, edgecolor='black')
                self.ax_pa.plot(xs, pdf, linestyle='--', linewidth=2)
                self.ax_pa.set_title(f"Uniforme: a={a:.4g}, b={b:.4g}")
                self.tree_result.insert("", "end", values=(f"{stat:.4g}", f"{p:.4g}", conclusion))
                self.detail_text.insert(tk.END, f"KS Uniforme: stat={stat:.6g}, p={p:.6g}\n")
                if chi2 is not None:
                    self.detail_text.insert(tk.END, f"Chi2 (binned): chi2={chi2:.6g}, p={pchi:.6g}\n")

            elif dist_name == "Poisson":
                lam = params.get("lambda", np.mean(datos))
                # Chi-cuadrado discreta
                vals, counts = np.unique(datos.astype(int), return_counts=True)
                chi2, pchi, tabla = chi_square_test_discrete((vals, counts), stats.poisson.pmf, (lam,))
                conclusion = "No se rechaza H0" if (pchi is not None and pchi > 0.05) else "Se rechaza H0"
                self.ax_pa.bar(vals, counts, alpha=0.7)
                pmf_vals = stats.poisson.pmf(vals, mu=lam) * len(datos)
                self.ax_pa.plot(vals, pmf_vals, linestyle='--', marker='o')
                self.ax_pa.set_title(f"Poisson: lambda={lam:.4g}")
                self.tree_result.insert("", "end", values=(f"{chi2:.4g}" if chi2 else "NA", f"{pchi:.4g}" if pchi else "NA", conclusion))
                self.detail_text.insert(tk.END, f"Chi2 Poisson: chi2={chi2}, p={pchi}\n")

            elif dist_name == "Binomial":
                trials = int(params.get("trials", 10))
                p = params.get("p", np.mean(datos) / trials if trials > 0 else 0.5)
                vals, counts = np.unique(datos.astype(int), return_counts=True)
                chi2, pchi, tabla = chi_square_test_discrete((vals, counts), stats.binom.pmf, (trials, p))
                conclusion = "No se rechaza H0" if (pchi is not None and pchi > 0.05) else "Se rechaza H0"
                self.ax_pa.bar(vals, counts, alpha=0.7)
                pmf_vals = stats.binom.pmf(vals, n=trials, p=p) * len(datos)
                self.ax_pa.plot(vals, pmf_vals, linestyle='--', marker='o')
                self.ax_pa.set_title(f"Binomial: trials={trials}, p={p:.4g}")
                self.tree_result.insert("", "end", values=(f"{chi2:.4g}" if chi2 else "NA", f"{pchi:.4g}" if pchi else "NA", conclusion))
                self.detail_text.insert(tk.END, f"Chi2 Binomial: chi2={chi2}, p={pchi}\n")

            else:
                messagebox.showerror("Error", "Distribución no soportada.")
                return

            # advertencia sobre parámetros estimados
            self.detail_text.insert(tk.END, "\nNota: Si los parámetros fueron estimados desde los mismos datos,\nlos p-valores del KS/Chi2 pueden no ser exactos (necesita corrección o bootstrap).\n")
            self.canvas_pa.draw()
        except Exception as e:
            messagebox.showerror("Error en prueba", f"Ocurrió un error: {e}")

    # -------------------------------
    # 3) Método de Monte Carlo
    # -------------------------------
    def metodo_montecarlo(self):
        self.clear_frame()
        tk.Label(self.root, text="Método de Monte Carlo",
                 font=("Arial", 14, "bold"), bg="#f5f5f5").pack(pady=10)

        frame = tk.Frame(self.root, bg="#f5f5f5")
        frame.pack(pady=6, fill="x")

        tk.Label(frame, text="Seleccione problema:", bg="#f5f5f5").grid(row=0, column=0, sticky="w")
        problema_cb = ttk.Combobox(frame, values=["Estimación de π", "Integración (∫ f(x) dx)"], state="readonly", width=24)
        problema_cb.grid(row=0, column=1, padx=6)
        problema_cb.set("Estimación de π")

        tk.Label(frame, text="Número de muestras (n):", bg="#f5f5f5").grid(row=1, column=0, sticky="w")
        n_entry = tk.Entry(frame)
        n_entry.grid(row=1, column=1, padx=6)
        n_entry.insert(0, "5000")

        tk.Label(frame, text="Semilla (opcional):", bg="#f5f5f5").grid(row=2, column=0, sticky="w")
        seed_entry = tk.Entry(frame)
        seed_entry.grid(row=2, column=1, padx=6)

        tk.Label(frame, text="Modo semilla:", bg="#f5f5f5").grid(row=3, column=0, sticky="w")
        seed_mode_var = tk.StringVar(value="auto")
        tk.Radiobutton(frame, text="Automática", variable=seed_mode_var, value="auto", bg="#f5f5f5").grid(row=3, column=1, sticky="w")
        tk.Radiobutton(frame, text="Usuario", variable=seed_mode_var, value="user", bg="#f5f5f5").grid(row=3, column=2, sticky="w")

        # Para integración: función a integrar (por defecto f(x)=x^2 en [0,1])
        int_frame = tk.LabelFrame(self.root, text="Configuración para Integración (si aplica)")
        int_frame.pack(fill="x", padx=6, pady=6)
        tk.Label(int_frame, text="Función f(x) (python expression con x):").grid(row=0, column=0, sticky="w")
        func_entry = tk.Entry(int_frame, width=40)
        func_entry.grid(row=0, column=1, padx=6)
        func_entry.insert(0, "x**2")
        tk.Label(int_frame, text="Intervalo [a,b]:").grid(row=1, column=0, sticky="w")
        a_entry = tk.Entry(int_frame, width=8); a_entry.grid(row=1, column=1, sticky="w", padx=6); a_entry.insert(0,"0.0")
        b_entry = tk.Entry(int_frame, width=8); b_entry.grid(row=1, column=1, sticky="w", padx=(80,6)); b_entry.insert(0,"1.0")

        display = tk.Frame(self.root, bg="#f5f5f5")
        display.pack(fill="both", expand=True, padx=6, pady=6)

        left = tk.Frame(display, bg="#f5f5f5")
        left.pack(side="left", fill="both", expand=True)
        fig = plt.Figure(figsize=(7,5))
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=left)
        canvas.get_tk_widget().pack(fill="both", expand=True)

        right = tk.Frame(display, width=340, bg="#f5f5f5")
        right.pack(side="right", fill="y")
        result_text = tk.Text(right, width=44, height=20)
        result_text.pack(pady=6)

        def ejecutar_mc():
            n = safe_int(n_entry.get(), None)
            if n is None or n <= 0:
                messagebox.showerror("Error", "Número de muestras inválido.")
                return
            # semilla
            seed_mode = seed_mode_var.get()
            if seed_mode == "user":
                s_raw = seed_entry.get().strip()
                if s_raw == "":
                    messagebox.showerror("Error", "Semilla de usuario seleccionada, ingrese un entero.")
                    return
                seed_val = safe_int(s_raw, None)
                if seed_val is None:
                    messagebox.showerror("Error", "Semilla inválida.")
                    return
                lcg = LCG(seed_val)
            else:
                lcg = LCG(int(time.time()) & 0xFFFFFFFF)

            problema = problema_cb.get()
            result_text.delete("1.0", tk.END)
            ax.clear()

            if problema == "Estimación de π":
                # generamos n puntos (x,y) en [0,1]^2
                xs = np.array([lcg.rand() for _ in range(n)])
                ys = np.array([lcg.rand() for _ in range(n)])
                dentro = (xs**2 + ys**2) <= 1.0
                pi_est = 4.0 * np.mean(dentro)
                ax.scatter(xs[dentro], ys[dentro], s=2)
                ax.scatter(xs[~dentro], ys[~dentro], s=2)
                ax.set_aspect('equal', 'box')
                ax.set_title(f"Estimación de π ≈ {pi_est:.6g} (n={n})")
                result_text.insert(tk.END, f"Estimación de π = {pi_est:.10g}\n")
                result_text.insert(tk.END, f"Proporción dentro del cuarto de círculo: {np.mean(dentro):.6g}\n")
                canvas.draw()

            elif problema == "Integración (∫ f(x) dx)":
                a = safe_float(a_entry.get(), None)
                b = safe_float(b_entry.get(), None)
                if a is None or b is None or b <= a:
                    messagebox.showerror("Error", "Intervalo inválido (a < b).")
                    return
                f_expr = func_entry.get().strip()
                # construir función segura (limitado)
                def f(x):
                    # x puede ser numpy array o float
                    try:
                        # permitir solo algunas funciones de math y numpy
                        safe_dict = {"x": x, "np": np, "math": math}
                        return eval(f_expr, {"__builtins__": {}}, safe_dict)
                    except Exception as e:
                        raise ValueError(f"Error en f(x): {e}")

                # Monte Carlo simple en [a,b]
                xs = np.array([a + (b - a) * lcg.rand() for _ in range(n)])
                try:
                    ys = f(xs)
                except Exception as e:
                    messagebox.showerror("Error función", f"No se pudo evaluar f(x): {e}")
                    return
                # estimación del integral
                mean_f = np.mean(ys)
                integral = (b - a) * mean_f
                # Graficar f(x) y puntos
                xplot = np.linspace(a, b, 300)
                try:
                    yplot = f(xplot)
                except Exception:
                    yplot = None
                ax.scatter(xs, ys, s=6)
                if yplot is not None:
                    ax.plot(xplot, yplot, linewidth=2)
                ax.set_title(f"MC Integración: ∫ f(x) dx ≈ {integral:.6g}")
                result_text.insert(tk.END, f"Estimación integral = {integral:.10g}\n")
                result_text.insert(tk.END, f"Media de f(x) = {mean_f:.10g}\n")
                canvas.draw()
            else:
                messagebox.showerror("Error", "Problema de Monte Carlo no seleccionado.")
                return

        btn_frame = tk.Frame(self.root, bg="#f5f5f5")
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Ejecutar", command=ejecutar_mc, bg="#007acc", fg="white", width=18).pack(side="left", padx=6)
        tk.Button(btn_frame, text="Volver", command=self.main_menu, width=12).pack(side="right", padx=6)

    # -------------------------------
    # 4) DOCUMENTACIÓN (pestaña dentro del menú)
    # -------------------------------
    def documentacion(self):
        # muestra la documentación dentro de la ventana principal (como una pestaña del menú)
        self.clear_frame()
        tk.Label(self.root, text="📘 Documentación del Proyecto", font=("Arial", 16, "bold"), bg="#f5f5f5").pack(pady=10)
        container = tk.Frame(self.root, bg="#f5f5f5")
        container.pack(fill="both", expand=True, padx=12, pady=6)

        # Text con scrollbar
        text_frame = tk.Frame(container, bg="#ffffff", bd=1, relief="sunken")
        text_frame.pack(fill="both", expand=True, padx=8, pady=6)
        doc_text = tk.Text(text_frame, wrap="word", padx=12, pady=12, font=("Calibri", 11))
        scrollbar = tk.Scrollbar(text_frame, command=doc_text.yview)
        doc_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        doc_text.pack(side="left", fill="both", expand=True)

        # Contenido de documentación (puedes editarlo si quieres)
        documentation_content = f"""
TÍTULO
   Estadistica Computacional - Proyecto 

AUTOR
    Ronaldhino Jinez Incacutipa

INSTITUCIÓN
    Universidad Nacional del Altiplano - Facultad de Ingeniería Estadística e Informática
    Curso: Estadistica Computacional
    Docente: Edgardo Quispe Yapo

RESUMEN
    Esta aplicación es una herramienta educativa que implementa conceptos fundamentales
    de simulación: generación de números aleatorios con un PRNG propio (LCG), generación
    de variables aleatorias para diferentes distribuciones (Binomial, Poisson, Uniforme,
    Exponencial y Normal), pruebas de ajuste (Kolmogorov-Smirnov y Chi-cuadrado), y métodos
    de Monte Carlo (estimación de π e integración numérica por muestreo).

DEPENDENCIAS
    - Python 3.8+ (recomendado)
    - numpy
    - scipy
    - matplotlib
    Instalación: pip install numpy scipy matplotlib

ESTRUCTURA DEL PROGRAMA
    - Clase LCG: Generador congruencial lineal (semilla, rand(), randint()).
    - Funciones gen_*: Generadores de cada distribución que usan la instancia LCG.
      * gen_uniform, gen_exponential, gen_normal_boxmuller, gen_binomial, gen_poisson_knuth
    - Utilidades: funciones de validación, lectura/escritura y parsing.
    - Pruebas estadísticas: chi_square_test_continuous y chi_square_test_discrete.
    - Interfaz Tkinter:
      * Menú principal con opciones: Generar variables, Prueba de ajuste, Monte Carlo, Documentación.
      * Cada opción abre una vista funcional para configurar parámetros, generar/cargar datos,
        ejecutar pruebas y visualizar resultados.

INSTRUCCIONES DE USO
    1) Generación de variables:
        - Seleccione la distribución, ajuste parámetros (si desea) y la semilla (opcional).
        - Presione 'Generar'. Puede exportar resultados a .txt.
    2) Prueba de ajuste:
        - Cargue datos desde archivo o pegue manualmente (valores separados por espacios/comas).
        - Seleccione la distribución a probar y (opcionalmente) parámetros a fijar.
        - Presione 'Ejecutar prueba' para ver KS/Chi2 y gráficos.
    3) Monte Carlo:
        - Estimación de π: genera puntos aleatorios en [0,1]^2.
        - Integración: ingrese f(x) como expresión de Python (p. ej. x**2), intervalo [a,b] y n.
          * Nota: eval se ejecuta en un entorno limitado (solo numpy y math disponibles).

NOTAS METODOLÓGICAS
    - Kolmogorov-Smirnov es apropiado para distribuciones continuas; para discretas se usa chi-cuadrado.
    - Cuando los parámetros se estiman a partir de los mismos datos, los p-valores no son exactos:
      conviene usar corrección o métodos de remuestreo (bootstrap) para una inferencia más rigurosa.
    - En chi-cuadrado, las clases con expectativa baja pueden invalidar la prueba; considere fusionarlas.

LIMITACIONES Y EXTENSIONES
    - El LCG implementado es simple y suficiente para fines educativos, pero no debe usarse para
      simulaciones que requieran alta calidad estadística o criptografía.
    - Extender: añadir más generadores (Gamma, Beta), tests adicionales (Anderson-Darling), GUI con
      pestañas reales (ttk.Notebook) o exportar reportes en PDF.

CONTACTO
    Autor: Ronaldhino Jinez Incacutipa
    correo:ronaldhinojinezincacutip@gmail.com

VERSIÓN
    1.0 — Versión entregada con documentación integrada en la aplicación.
"""
        doc_text.insert("1.0", documentation_content)
        doc_text.config(state="disabled")

        # Botones abajo
        btns = tk.Frame(container, bg="#f5f5f5")
        btns.pack(fill="x", padx=8, pady=(2,8))
        def export_doc():
            ruta = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Archivo de texto", "*.txt")], title="Exportar documentación")
            if not ruta:
                return
            try:
                with open(ruta, "w", encoding="utf-8") as f:
                    f.write(documentation_content)
                messagebox.showinfo("Éxito", f"Documentación guardada en {ruta}")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar: {e}")

        tk.Button(btns, text="Exportar documentación (.txt)", command=export_doc, bg="#007acc", fg="white").pack(side="left", padx=6)
        tk.Button(btns, text="Volver", command=self.main_menu, width=12).pack(side="right", padx=6)

    # Método alternativo: popup rápido (arriba derecha)
    def documentacion_popup(self):
        win = tk.Toplevel(self.root)
        win.title("Documentación - Vista rápida")
        win.geometry("700x520")
        text = tk.Text(win, wrap="word", padx=10, pady=10)
        text.pack(fill="both", expand=True, side="left")
        scroll = tk.Scrollbar(win, command=text.yview)
        scroll.pack(side="right", fill="y")
        text.configure(yscrollcommand=scroll.set)

        quick_doc = (
            "Estadistica Computacional - Documentación (vista rápida)\n\n"
            "Autor: Ronaldhino Jinez Incacutipa\n"
            "Universidad Nacional del Altiplano - Facultad de Ingeniería Estadística e Informática\n\n"
            "Use la opción '📘 DOCUMENTACIÓN' en el menú principal para ver la documentación completa."
        )
        text.insert("1.0", quick_doc)
        text.config(state="disabled")

# -------------------------------
# Ejecutar la aplicación
# -------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    root.title("Estadística Computacional — SALIR CON ESC")
    root.state('zoomed')  
    app = SimulacionComputacionalApp(root)
    root.mainloop()
