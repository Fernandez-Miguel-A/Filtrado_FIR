import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, hilbert



def detectar_pulso_fir(senal_filtrada, umbral_factor=0.6):
    """
    Detecta pulsos de una frecuencia específica usando un filtro FIR y la envolvente de Hilbert.
    
    Parámetros:
    - senal: numpy array con la señal ruidosa de entrada.
    - fs: Frecuencia de muestreo en Hz.
    - f_pulsos: Frecuencia central del tono a detectar en Hz.
    - ancho_banda: Ancho de banda total del filtro pasa-banda en Hz.
    - umbral_factor: Factor multiplicativo para definir el umbral de detección (0 a 1).
    
    Retorna:
    - senal_filtrada: Señal resultante del filtro FIR.
    - envolvente: Envolvente analítica de la señal filtrada.
    - instantes_deteccion: Máscara booleana o índices donde se detectó el pulso.
    """
    # 3. Aplicar el filtro FIR a la señal ruidosa
    ##senal_filtrada = lfilter(coeffs_fir, 1.0, senal) ## analoga a "arm_fir_q15()"

    # 4. Calcular la envolvente usando la Transformada de Hilbert
    senal_analitica = hilbert(senal_filtrada)
    envolvente = np.abs(senal_analitica)
    
    # 5. Detección mediante umbral sobre la envolvente normalizada
    max_env = np.max(envolvente)



    ##### Se asegura que el pulso esta dentro del 60% del maximo
    if max_env > 0:
        envolvente_norm = envolvente / max_env ## normaliza: rango[1.0 - 0.0]
    else:
        envolvente_norm = envolvente
        
    instantes_deteccion = envolvente_norm > umbral_factor
    
    return envolvente, instantes_deteccion


def diseñar_fir_pasa_altos(fs, fc, N):
    if N % 2 == 0:
        raise ValueError("El número de taps N debe ser impar.")
    
    M = N - 1
    centro = M // 2
    wc = 2 * np.pi * (fc / fs)
    n = np.arange(N)
    
    # Evitar división por cero en el índice central
    denom = np.pi * (n - centro)
    denom[centro] = 1.0
    
    # Respuesta al impulso ideal
    h_ideal = -np.sin(wc * (n - centro)) / denom
    h_ideal[centro] = 1.0 - (wc / np.pi)
    
    # Ventana de Hamming
    w = 0.54 - 0.46 * np.cos(2 * np.pi * n / M)
    
    return h_ideal * w


def diseñar_fir_pasa_bajos(fs, fc, N):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("La frecuencia de muestreo fs debe ser positiva.")
    if not np.isfinite(fc) or not 0 < fc < fs / 2:
        raise ValueError("La frecuencia de corte fc debe estar entre 0 y fs/2.")
    if not isinstance(N, (int, np.integer)) or N < 3 or N % 2 == 0:
        raise ValueError("El número de taps N debe ser impar y mayor o igual que 3.")
    
    M = N - 1
    centro = M // 2
    wc = 2 * np.pi * (fc / fs)
    n = np.arange(N)
    
    denom = np.pi * (n - centro)
    denom[centro] = 1.0
    
    h_ideal = np.sin(wc * (n - centro)) / denom
    h_ideal[centro] = wc / np.pi
    
    w = 0.54 - 0.46 * np.cos(2 * np.pi * n / M)
    
    return h_ideal * w


def diseñar_fir_pasa_banda(fs, fc_low, fc_high, N):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("La frecuencia de muestreo fs debe ser positiva.")
    if (
        not np.isfinite(fc_low)
        or not np.isfinite(fc_high)
        or not 0 < fc_low < fc_high < fs / 2
    ):
        raise ValueError(
            "Las frecuencias de corte deben cumplir 0 < fc_low < fc_high < fs/2."
        )
    if not isinstance(N, (int, np.integer)) or N < 3 or N % 2 == 0:
        raise ValueError("El número de taps N debe ser impar y mayor o igual que 3.")
    
    M = N - 1
    centro = M // 2
    wc_low = 2 * np.pi * (fc_low / fs)
    wc_high = 2 * np.pi * (fc_high / fs)
    n = np.arange(N)
    desplazamiento = n - centro
    
    denom = np.pi * desplazamiento
    denom[centro] = 1.0
    
    h_ideal = (
        np.sin(wc_high * desplazamiento) - np.sin(wc_low * desplazamiento)
    ) / denom
    h_ideal[centro] = (wc_high - wc_low) / np.pi
    
    w = 0.54 - 0.46 * np.cos(2 * np.pi * n / M)
    
    return h_ideal * w


class Detector75HzTiempoReal:
    def __init__(
        self,
        fs=1000.0,
        f_objetivo=75.0,
        ancho_banda=20.0,
        num_taps=None,
        umbral_amplitud=0.3,
    ):
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("La frecuencia de muestreo fs debe ser positiva.")
        if not np.isfinite(f_objetivo) or f_objetivo <= 0:
            raise ValueError("La frecuencia objetivo debe ser positiva.")
        if not np.isfinite(ancho_banda) or ancho_banda <= 0:
            raise ValueError("El ancho de banda debe ser positivo.")
        if not np.isfinite(umbral_amplitud) or umbral_amplitud < 0:
            raise ValueError("El umbral de amplitud debe ser no negativo.")

        self.fs = float(fs)
        self.f_objetivo = float(f_objetivo)
        self.umbral_amplitud = float(umbral_amplitud)
        if num_taps is None:
            num_taps = max(31, int(np.ceil(0.05 * self.fs)))
            if num_taps % 2 == 0:
                num_taps += 1
        fc_low = self.f_objetivo - ancho_banda / 2
        fc_high = self.f_objetivo + ancho_banda / 2
        self.coeficientes = diseñar_fir_pasa_banda(
            self.fs, fc_low, fc_high, num_taps
        )
        self.estado_fir = np.zeros(len(self.coeficientes) - 1)

        muestras_por_ciclo = max(3, round(self.fs / self.f_objetivo))
        self.coeficientes_potencia = np.ones(muestras_por_ciclo) / muestras_por_ciclo
        self.estado_potencia = np.zeros(muestras_por_ciclo - 1)
        self.muestras_estabilizacion = (
            len(self.coeficientes) + len(self.coeficientes_potencia) - 2
        )
        self.indice_muestra = 0
        self.estado_detectado = False

    def procesar_bloque(self, muestras):
        """Procesa muestras nuevas y conserva el estado entre llamadas."""
        muestras = np.asarray(muestras, dtype=float)
        if muestras.ndim != 1:
            raise ValueError("El bloque debe ser una secuencia unidimensional.")
        if not np.all(np.isfinite(muestras)):
            raise ValueError("El bloque contiene valores no finitos.")
        if muestras.size == 0:
            return np.array([]), np.array([]), np.array([], dtype=bool), []

        filtrada, self.estado_fir = lfilter(
            self.coeficientes, [1.0], muestras, zi=self.estado_fir
        )
        potencia, self.estado_potencia = lfilter(
            self.coeficientes_potencia,
            [1.0],
            filtrada**2,
            zi=self.estado_potencia,
        )
        envolvente = np.sqrt(np.maximum(2.0 * potencia, 0.0))
        detecciones = envolvente >= self.umbral_amplitud
        muestras_restantes = max(
            0, self.muestras_estabilizacion - self.indice_muestra
        )
        detecciones[:muestras_restantes] = False

        cambios = detecciones & ~np.r_[self.estado_detectado, detecciones[:-1]]
        eventos = [
            {
                "muestra": self.indice_muestra + int(indice),
                "tiempo_s": (self.indice_muestra + int(indice)) / self.fs,
                "amplitud": float(envolvente[indice]),
            }
            for indice in np.flatnonzero(cambios)
        ]
        self.estado_detectado = bool(detecciones[-1])
        self.indice_muestra += muestras.size
        return filtrada, envolvente, detecciones, eventos


# 1. Parámetros del filtro
fs = 1000.0   # Frecuencia de muestreo (Hz)
fc = 200.0    # Frecuencia de corte (Hz)
N = max(31, int(np.ceil(0.05 * fs)))
if N % 2 == 0:
    N += 1

# 2. Generar señal en el tiempo (1 segundo)
duracion = 1.0
t = np.arange(int(fs * duracion)) / fs
f_baja = 50.0   # Componente de 50 Hz (debe eliminarse)
f_alta = 300.0  # Componente de 300 Hz (debe pasar)
f_pulsos = 75.0

componente_baja = np.sin(2 * np.pi * f_baja * t)
componente_alta = np.sin(2 * np.pi * f_alta * t)
componente_pulsos = np.zeros_like(t)
for inicio, fin in ((0.08, 0.16), (0.24, 0.32), (0.60, 0.60 + .08*3)):
    mascara_pulso = (t >= inicio) & (t < fin)
    componente_pulsos[mascara_pulso] = (
        4.0 * np.sin(2 * np.pi * f_pulsos * t[mascara_pulso])
    )

# Entrada: suma de ambas senoides
entrada = componente_baja + componente_alta + componente_pulsos

# 3. Filtrar aplicando convolución
h_high = diseñar_fir_pasa_altos(fs, fc, N)
salida_high = np.convolve(entrada, h_high, mode='same')

h_low = diseñar_fir_pasa_bajos(fs, fc, N)
salida_low = np.convolve(entrada, h_low, mode='same')

h_band = diseñar_fir_pasa_banda(fs, 75-10, 75+10, N)
salida_band = np.convolve(entrada, h_band, mode='same')
env, detecciones = detectar_pulso_fir(salida_band)

tam_bloque = max(1, round(0.05 * fs))  # 50 ms por bloque
umbral_detector = 0.35  # Amplitud mínima tras el filtro pasa-banda
detector = Detector75HzTiempoReal(
    fs=fs, f_objetivo=f_pulsos, umbral_amplitud=umbral_detector
)
entrada = entrada[250:900]
t = t[250:900]
salida_band = np.empty_like(entrada)
env = np.empty_like(entrada)
detecciones = np.zeros(len(entrada), dtype=bool)

plt.ion()
fig_rt, ax_rt = plt.subplots(figsize=(10, 5))
linea_entrada, = ax_rt.plot([], [], color='blue', alpha=0.6, label='Entrada')
linea_filtrada, = ax_rt.plot([], [], color='orange', label='FIR pasa-banda 65-85 Hz')
linea_env, = ax_rt.plot([], [], color='red', label='Envolvente RMS')
linea_det, = ax_rt.plot([], [], color='green', label='Detección 75 Hz')
ax_rt.set_title('Detector de 75 Hz en tiempo real (procesamiento por bloques)')
ax_rt.set_xlabel('Tiempo (ms)')
ax_rt.set_ylabel('Amplitud')
ax_rt.set_xlim(0, t[-1] * 1000)
ax_rt.set_ylim(-1.5, 1.5)
ax_rt.grid(True, linestyle='--', alpha=0.6)
ax_rt.legend(loc='upper right')

for i in range(0, len(entrada), tam_bloque):
    j = min(i + tam_bloque, len(entrada))
    bloque_filtrado, bloque_env, bloque_det, eventos = detector.procesar_bloque(
        entrada[i:j]
    )
    salida_band[i:j] = bloque_filtrado
    env[i:j] = bloque_env
    detecciones[i:j] = bloque_det

    tiempo_actual = t[:j] * 1000
    linea_entrada.set_data(tiempo_actual, entrada[:j])
    linea_filtrada.set_data(tiempo_actual, salida_band[:j])
    linea_env.set_data(tiempo_actual, env[:j])
    linea_det.set_data(tiempo_actual, detecciones[:j].astype(float))
    fig_rt.canvas.draw_idle()
    fig_rt.canvas.flush_events()
    plt.pause((j - i) / fs)

    for evento in eventos:
        print(
            f"75 Hz detectados en t={evento['tiempo_s']:.3f} s "
            f"(muestra {evento['muestra']}, amplitud={evento['amplitud']:.3f})"
        )

plt.ioff()

# 4. Graficación comparativa
plt.figure(figsize=(10, 7))

entrada = componente_baja + componente_alta + componente_pulsos
t = np.arange(int(fs * duracion)) / fs

# Gráfica 1: Entrada mezclada
plt.subplot(4, 1, 1)
plt.plot(t * 1000, entrada, color='crimson', label='Entrada (50 Hz + 300 Hz + 75 Hz)')
plt.title('1. Señal de Entrada Mezclada (Se observan las ondulaciones de baja frecuencia)')
plt.ylabel('Amplitud')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

# Gráfica 2: Referencia de alta frecuencia pura
plt.subplot(4, 1, 2)
plt.plot(t * 1000, componente_baja, color='darkgreen', linestyle='--', label='Componente pura de 300 Hz')
plt.title('2. Señal Objetivo Ideal (Solo 300 Hz)')
plt.ylabel('Amplitud')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

# Gráfica 3: Salida filtrada filtrada pasa altos
plt.subplot(4, 1, 3)
plt.plot(t * 1000, salida_high, color='royalblue', label='Salida Filtrada (FIR Pasa Altos)')
plt.title('3. Señal Salida Filtrada (Oscilaciones lentas eliminadas)')
plt.xlabel('Tiempo (ms)')
plt.ylabel('Amplitud')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

# Gráfica 4: Salida filtrada pasa bajos
plt.subplot(4, 1, 4)
plt.plot(t * 1000, salida_low, color='red', label='Salida Filtrada (FIR Pasa Bajos)')
plt.title('3. Señal Salida Filtrada (Oscilaciones lentas eliminadas)')
plt.xlabel('Tiempo (ms)')
plt.ylabel('Amplitud')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()
