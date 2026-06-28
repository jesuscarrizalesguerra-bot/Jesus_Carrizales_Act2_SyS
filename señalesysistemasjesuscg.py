# =====================================================
# Actividad Formativa 2
# Simulación y análisis de señales con la Transformada de Fourier
# Autor: Jesús Carrizales Guerra
# =====================================================

# Importar bibliotecas necesarias
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Parámetros del tiempo
# =====================================================

t = np.linspace(0, 1, 1000)  # tiempo de 0 a 1 segundo
# =====================================================
# SEÑALES BÁSICAS
# =====================================================

# 1. Señal senoidal
f = 5  # frecuencia en Hz
senal_seno = np.sin(2 * np.pi * f * t)

# 2. Señal escalón
senal_escalon = np.heaviside(t - 0.5, 1)

# 3. Pulso rectangular
senal_pulso = np.where((t >= 0.3) & (t <= 0.7), 1, 0)

# =====================================================
# GRÁFICAS EN EL DOMINIO DEL TIEMPO
# =====================================================

plt.figure(figsize=(10,6))

plt.subplot(3,1,1)
plt.plot(t, senal_seno)
plt.title("Señal Senoidal")

plt.subplot(3,1,2)
plt.plot(t, senal_escalon)
plt.title("Señal Escalón")

plt.subplot(3,1,3)
plt.plot(t, senal_pulso)
plt.title("Pulso Rectangular")

plt.tight_layout()
plt.show()

# =====================================================
# TRANSFORMADA DE FOURIER
# =====================================================

fft_seno = np.fft.fft(senal_seno)
fft_escalon = np.fft.fft(senal_escalon)
fft_pulso = np.fft.fft(senal_pulso)

frecuencia = np.fft.fftfreq(len(t), d=t[1]-t[0])

# =====================================================
# DOMINIO DE LA FRECUENCIA (MAGNITUD)
# =====================================================

plt.figure(figsize=(10,6))

plt.subplot(3,1,1)
plt.plot(frecuencia, np.abs(fft_seno))
plt.title("FFT - Senoidal")

plt.subplot(3,1,2)
plt.plot(frecuencia, np.abs(fft_escalon))
plt.title("FFT - Escalón")

plt.subplot(3,1,3)
plt.plot(frecuencia, np.abs(fft_pulso))
plt.title("FFT - Pulso")

plt.tight_layout()
plt.show()

# =====================================================
# PROPIEDAD: LINEALIDAD
# =====================================================

senal_lineal = senal_seno + senal_pulso

fft_lineal = np.fft.fft(senal_lineal)

plt.figure()
plt.plot(frecuencia, np.abs(fft_lineal))
plt.title("FFT - Combinación de señales (Linealidad)")
plt.show()

# =====================================================
# PROPIEDAD: DESPLAZAMIENTO EN EL TIEMPO
# =====================================================

t_shift = np.linspace(0, 1, 1000)
senal_shift = np.sin(2 * np.pi * 5 * (t_shift - 0.2))

fft_shift = np.fft.fft(senal_shift)

plt.figure()
plt.plot(frecuencia, np.abs(fft_shift))
plt.title("FFT - Desplazamiento en el tiempo")
plt.show()

# =====================================================
# PROPIEDAD: ESCALAMIENTO EN FRECUENCIA
# =====================================================

senal_escala = np.sin(2 * np.pi * 10 * t)

fft_escala = np.fft.fft(senal_escala)

plt.figure()
plt.plot(frecuencia, np.abs(fft_escala))
plt.title("FFT - Escalamiento en frecuencia")
plt.show()