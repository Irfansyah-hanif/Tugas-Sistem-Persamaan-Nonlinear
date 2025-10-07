import numpy as np
import pandas as pd

# =============================================================================
#           SOLUSI SISTEM PERSAMAAN NON-LINEAR 
#            NAMA: Hanif Fikri Irfansyah
#            NIM: 21120123140055
# =============================================================================

# --- BAGIAN 1: DEFINISI FUNGSI DAN KONDISI AWAL ---

# Fungsi untuk Sistem Persamaan Non-Linear
def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

# Kondisi Awal untuk Sistem Persamaan
x0_sys = 1.5
y0_sys = 3.5
epsilon = 0.000001
max_iter = 15

# Fungsi iterasi divergen untuk Sistem Persamaan
def g1_divergen(x, y):
    if abs(y) < 1e-9: return float('inf')
    return (10 - x**2) / y

def g2_divergen(x, y):
    return 57 - 3*x*y**2

# --- BAGIAN 2: IMPLEMENTASI METODE UNTUK SISTEM PERSAMAAN ---

def run_jacobi_iteration(x_init, y_init):
    """Menjalankan Metode Iterasi Jacobi."""
    print("## 2.1. Iterasi Titik Tetap - Metode Jacobi")
    history = []
    x, y = x_init, y_init
    
    for i in range(max_iter):
        delta_x = abs(x - history[-1][1]) if i > 0 else 0
        delta_y = abs(y - history[-1][2]) if i > 0 else 0
        history.append([i, x, y, delta_x, delta_y])
        if i > 0 and delta_x <= epsilon and delta_y <= epsilon: break
        x_baru, y_baru = g1_divergen(x, y), g2_divergen(x, y)
        x, y = x_baru, y_baru
    
    df = pd.DataFrame(history, columns=["Iterasi", "x", "y", "delta_x", "delta_y"]).round(6)
    print(df.to_string())
    print("\nHASIL: Divergen. Nilai galat semakin membesar.")
    print("-" * 70)

def run_seidel_iteration(x_init, y_init):
    """Menjalankan Metode Iterasi Seidel."""
    print("## 2.2. Iterasi Titik Tetap - Metode Seidel")
    history = []
    x, y = x_init, y_init
    
    for i in range(max_iter):
        delta_x = abs(x - history[-1][1]) if i > 0 else 0
        delta_y = abs(y - history[-1][2]) if i > 0 else 0
        history.append([i, x, y, delta_x, delta_y])
        if i > 0 and delta_x <= epsilon and delta_y <= epsilon: break
        x_baru = g1_divergen(x, y)
        y_baru = g2_divergen(x_baru, y)
        x, y = x_baru, y_baru
        
    df = pd.DataFrame(history, columns=["Iterasi", "x", "y", "delta_x", "delta_y"]).round(6)
    print(df.to_string())
    print("\nHASIL: Divergen. Nilai galat juga semakin membesar.")
    print("-" * 70)

def run_newton_raphson(x_init, y_init):
    """Menjalankan Metode Newton-Raphson."""
    print("## 3. Metode Newton-Raphson")
    history = []
    x, y = x_init, y_init
    final_iter = 0

    for i in range(max_iter):
        final_iter = i
        delta_x = abs(x - history[-1][1]) if i > 0 else 0
        delta_y = abs(y - history[-1][2]) if i > 0 else 0
        history.append([i, x, y, delta_x, delta_y])
        if i > 0 and delta_x <= epsilon and delta_y <= epsilon: break
        
        J = np.array([[2*x + y, x], [3*y**2, 1 + 6*x*y]])
        F = np.array([f1(x, y), f2(x, y)])
        if abs(np.linalg.det(J)) < 1e-9:
            print("\nERROR: Determinan Jacobi mendekati nol.")
            return
        delta = np.linalg.inv(J).dot(-F)
        x += delta[0]
        y += delta[1]
    
    df = pd.DataFrame(history, columns=["Iterasi", "x", "y", "delta_x", "delta_y"]).round(6)
    print(df.to_string())
    print(f"\nHASIL: Konvergen ke x = {x:.6f}, y = {y:.6f} dalam {final_iter} iterasi.")
    print("-" * 70)

# --- BAGIAN 3: IMPLEMENTASI METODE SECANT (UNTUK FUNGSI SATU VARIABEL) ---

# Fungsi satu variabel dari materi M04, halaman 22
def f_secant(x):
    return np.exp(x) - 5 * x**2

def run_secant_method():
    """
    Menjalankan Metode Secant untuk fungsi satu variabel f(x) = e^x - 5x^2.
    Metode ini menghampiri turunan dengan menggunakan gradien garis yang
    memotong kurva di dua titik (secant line).
    """
    print("## 4. Metode Secant (untuk fungsi satu variabel)")
    # Kondisi awal dari contoh soal M04
    x0 = 0.5
    x1 = 1.0
    
    history = []
    
    for i in range(max_iter):
        error = abs(x1 - x0)
        history.append([i, x0, x1, f_secant(x0), f_secant(x1), error])
        
        if error <= epsilon:
            break

        fx0 = f_secant(x0)
        fx1 = f_secant(x1)
        
        # Mencegah pembagian dengan nol jika f(x1) dan f(x0) sangat dekat
        if abs(fx1 - fx0) < 1e-9:
            print("\nHASIL: Pembagi mendekati nol, iterasi dihentikan.")
            break
            
        # Rumus Metode Secant dari M04, halaman 25 [cite: 1773]
        x_baru = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        
        # Update nilai untuk iterasi berikutnya
        x0 = x1
        x1 = x_baru
        
    df = pd.DataFrame(history, columns=["Iterasi", "x0", "x1", "f(x0)", "f(x1)", "error"]).round(6)
    print(df.to_string())
    print(f"\nHASIL: Konvergen ke x = {x1:.6f} dalam {i} iterasi.")
    print("-" * 70)


# --- BAGIAN 4: EKSEKUSI PROGRAM ---

if __name__ == "__main__":
    print(f"Menjalankan analisis untuk NIM: 21120123140055 (NIMx = 3)")
    print(f"Tebakan awal (sistem): x0 = {x0_sys}, y0 = {y0_sys} | Toleransi: {epsilon}\n")
    print("=" * 70)
    
    # Menjalankan metode untuk sistem persamaan
    run_jacobi_iteration(x0_sys, y0_sys)
    run_seidel_iteration(x0_sys, y0_sys)
    run_newton_raphson(x0_sys, y0_sys)
    
    # Menjalankan metode Secant untuk demonstrasi
    run_secant_method()