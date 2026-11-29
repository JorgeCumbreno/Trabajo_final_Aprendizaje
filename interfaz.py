import os
import customtkinter as ctk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import hopfield 

N = 10
def cargar_dataset(ruta_principal, tamano=(250, 250)):
    imagenes_recolectadas = []
    nombres_recolectados = []  
    contador = 0
    extensiones_validas = {".png", ".jpg", ".jpeg", ".bmp"}  # Debido a unos problemas que he tenido con la mezcla de formatos, ponemos estas extensiones
    
    print(f"Cargando dataset desde: {ruta_principal}")
    for raiz, _, archivos in os.walk(ruta_principal):
        for archivo in archivos:
            extension = os.path.splitext(archivo)[1].lower()
            if extension in extensiones_validas:
                ruta_completa = os.path.join(raiz, archivo)
                try:
                    # Recolectar imágenes
                    img = Image.open(ruta_completa).convert('L').resize(tamano)
                    imagenes_recolectadas.append(np.array(img, dtype=np.float32)) 
                    nombre_base = os.path.splitext(archivo)[0]
                    nombres_recolectados.append(nombre_base)
                    
                    print(f"Número de archivos cargados: {contador}")
                    contador += 1
                except Exception:
                    pass
    return imagenes_recolectadas, nombres_recolectados, contador  # Devuelve las imágenes, los nombres y el número de imágenes que ha recolectado

class HopfieldApp:
    def __init__(self, root, redes_entrenadas, lista_imgs, lista_nombres, alto=250, ancho=250):
        self.root = root
        self.root.title("Hopfield: Reconstrucción por Votación de Parches") 
        
        self.redes_hopfield = redes_entrenadas
        self.lista_imgs = lista_imgs 
        self.lista_nombres = lista_nombres 
        self.alto = alto
        self.ancho = ancho
        self.num_zonas = N  # Como vamos a trocear la imagen en una matriz de NxN (lo llamamos N para que sea más fácil jugar con los trozos)
        self.alto_zona = self.alto // self.num_zonas  # Cuántos pixeles equivale la altura y lo ancho
        self.ancho_zona = self.ancho // self.num_zonas

        # Dejamos preparada la imagen original
        self.imagen_visual_original = None
        self.imagen_gris_original = None 
        self.img_ruidosa_actual = None
        self.nombre_original = None
        
        self.capa_dibujo = Image.new('RGBA', (self.ancho, self.alto), (0,0,0,0)) # La imagen con la que vamos a jugar. ponemos una capa encima transparente que es lo que vamos a editar (A=0)
        self.dibujando = False

        # Colores del fondo
        color_fondo = "#1E2733"    
        color_borde = "#33B5E5"    
        color_hover = "#2C3A4A"    
        
        frame_controles = ctk.CTkFrame(root, fg_color="transparent")
        frame_controles.pack(pady=15)

        # Botón de cargar la imagen
        self.btn_cargar = ctk.CTkButton(
            frame_controles, text="Cargar Imagen", command=self.cargar_imagen,
            font=("Helvetica", 14, "bold"), fg_color=color_fondo, hover_color=color_hover, 
            border_color=color_borde, border_width=2, width=150
        )
        self.btn_cargar.grid(row=0, column=0, rowspan=2, padx=10, pady=5)

        # Slide para aplicar Ruido
        ctk.CTkLabel(frame_controles, text="Aplicar Ruido", font=("Helvetica", 12, "bold")).grid(row=0, column=1, sticky="s")
        self.escala_ruido = ctk.CTkSlider(
            frame_controles, from_=0, to=150, command=self.actualizar_vista, width=200, 
            progress_color=color_borde, button_color=color_fondo
        )
        self.escala_ruido.set(0)
        self.escala_ruido.grid(row=1, column=1, padx=10, sticky="n")

        # Botón de limpiar
        self.btn_limpiar = ctk.CTkButton(
            frame_controles, text="Limpiar Dibujo", command=self.limpiar_destruccion,
            font=("Helvetica", 12), fg_color=color_fondo, hover_color=color_hover, 
            border_color=color_borde, border_width=1, width=120
        )
        self.btn_limpiar.grid(row=1, column=2, padx=10)

        # Botón para recuperar el patrón
        self.btn_recuperar = ctk.CTkButton(
            frame_controles, text="Recuperar Patrón", command=self.recuperar,
            font=("Helvetica", 14, "bold"), fg_color=color_fondo, hover_color=color_hover, 
            border_color=color_borde, border_width=2, width=150
        )
        self.btn_recuperar.grid(row=0, column=3, rowspan=2, padx=10, pady=5)

        self.frame_imgs = ctk.CTkFrame(root, fg_color="transparent")
        self.frame_imgs.pack(pady=5)

        # Indicador de las imágenes: Original, Modificada y Recuperada
        ctk.CTkLabel(self.frame_imgs, text="Original", font=("Helvetica", 14, "bold")).grid(row=0, column=0, padx=15)
        ctk.CTkLabel(self.frame_imgs, text="Modificada ", font=("Helvetica", 14, "bold")).grid(row=0, column=1, padx=15)
        ctk.CTkLabel(self.frame_imgs, text="Recuperada", font=("Helvetica", 14, "bold")).grid(row=0, column=2, padx=15)

        # Imagen Original
        self.lbl_orig = ctk.CTkLabel(self.frame_imgs, text="")
        self.lbl_orig.grid(row=1, column=0, padx=15)

        # Imagen Modificada
        self.lbl_ruido = ctk.CTkLabel(self.frame_imgs, text="", cursor="pencil")
        self.lbl_ruido.grid(row=1, column=1, padx=15)

        # Imagen Recuperada
        self.lbl_recup = ctk.CTkLabel(self.frame_imgs, text="")
        self.lbl_recup.grid(row=1, column=2, padx=15)

        # Texto debajo de la Imagen Original
        self.lbl_nombre_orig = ctk.CTkLabel(self.frame_imgs, text="", font=("Helvetica", 15))
        self.lbl_nombre_orig.grid(row=2, column=0, padx=15, pady=2)

        # Texto debajo de la Imagen Modificada
        self.lbl_estado = ctk.CTkLabel(self.frame_imgs, text="", font=("Helvetica", 12, "italic"), text_color="gray")
        self.lbl_estado.grid(row=2, column=1, padx=15, pady=2)

        # Texto debajo de la Imagen Recuperada
        self.lbl_nombre_recup = ctk.CTkLabel(self.frame_imgs, text="", font=("Helvetica", 15, "bold"), text_color=color_borde)
        self.lbl_nombre_recup.grid(row=2, column=2, padx=15, pady=2)

        # Conectar las acciones del usuario con las funciones del código
        self.lbl_ruido.bind("<ButtonPress-1>", self.iniciar_dibujo)
        self.lbl_ruido.bind("<B1-Motion>", self.pintar)
        self.lbl_ruido.bind("<ButtonRelease-1>", self.detener_dibujo)
        
    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=[("Imágenes", "*.png;*.jpg;*.jpeg;*.bmp")]) # Abre el explorador de archivos para buscar la imagen (solo esos formatos)
        if ruta:
            # Imagen
            img_gris = Image.open(ruta).convert('L').resize((self.ancho, self.alto)) # Coger la imagen en blanco y negro
            self.imagen_gris_original = np.array(img_gris, dtype=np.float32) # Transformar la imagen en una matriz
            self.imagen_visual_original = img_gris.convert('RGB') # Guardar los colores de la original

            # Nombre
            nombre_archivo = os.path.basename(ruta)
            nombre_base = os.path.splitext(nombre_archivo)[0]
            self.nombre_original = nombre_base
            partes = nombre_base.split('_') # Separar el nombre en función de los "_"

            nombre = []
            conta = 0
            nombre_limpio = ""

            while conta < len(partes)-1:
                nombre.append(partes[conta])
                conta = conta+1

            for i in nombre:
                nombre_limpio = nombre_limpio + i + " "    

            # Cuando seleccionamos otra imagen, esto se encarga de que se cambie el nombre
            self.lbl_nombre_orig.configure(text=nombre_limpio) 
            self.lbl_nombre_recup.configure(text="")

            # Mostrar la imagen nueva y eliminar la antigua (junto a los garabatos que tenga)
            self.mostrar_imagen(self.imagen_visual_original, self.lbl_orig) 
            self.limpiar_destruccion() 
            self.lbl_recup.configure(image='')
            
    def limpiar_destruccion(self):
        self.capa_dibujo = Image.new('RGBA', (self.ancho, self.alto), (0,0,0,0)) # Poner capa encima
        self.escala_ruido.set(0) # Quitar todo el ruido
        self.actualizar_vista() 

    def actualizar_vista(self, val=None):
        if self.imagen_gris_original is None:
            return
            
        arr = np.copy(self.imagen_gris_original) 
        nivel_ruido = float(self.escala_ruido.get()) # Nivel actual de ruido

        # Generación de un ruido aleatorio
        if nivel_ruido > 0:
            ruido = np.random.normal(loc=0, scale=nivel_ruido, size=arr.shape)
            arr = np.clip(arr + ruido, 0, 255) # Aplicar el ruido

        # Convertir la matriz de ruido en imágenes   
        img_base = Image.fromarray(arr.astype(np.uint8)).convert('RGBA')
        img_base.alpha_composite(self.capa_dibujo)

        # Actualizar la imagen
        self.img_ruidosa_actual = np.array(img_base.convert('L'), dtype=np.float32) 
        self.mostrar_imagen(img_base.convert('RGB'), self.lbl_ruido) 
        
    def iniciar_dibujo(self, event):
        self.dibujando = True
        self.pintar(event)
        
    def pintar(self, event):
        if self.dibujando and self.imagen_gris_original is not None:
            w_widget = self.lbl_ruido.winfo_width()
            h_widget = self.lbl_ruido.winfo_height()
            if w_widget > 0 and h_widget > 0:
                x = int(event.x * (self.ancho / w_widget))
                y = int(event.y * (self.alto / h_widget))
                radio_pincel = 8
                draw = ImageDraw.Draw(self.capa_dibujo)
                draw.ellipse([x-radio_pincel, y-radio_pincel, x+radio_pincel, y+radio_pincel], fill=(0,0,0,255))
                self.actualizar_vista()
            
    def detener_dibujo(self, event):
        self.dibujando = False
            
    def recuperar(self):
        if self.img_ruidosa_actual is not None:
            imagen_stitched_2d = np.zeros((self.alto, self.ancho), dtype=np.uint8)
            matriz_aciertos = np.zeros((self.num_zonas, self.num_zonas), dtype=int)  # <--- AÑADIDO
            votos_nombres = []
            
            # Pasamos cada parche por su sub-red correspondiente
            idx_red = 0
            for i in range(self.num_zonas):
                for j in range(self.num_zonas): # Recorremos los parches
                    
                    # Cogemos el parche i,j
                    bloque_ruidoso = self.img_ruidosa_actual[
                        i*self.alto_zona : (i+1)*self.alto_zona, 
                        j*self.ancho_zona : (j+1)*self.ancho_zona  
                    ]
                    ruidosa_1d = bloque_ruidoso.flatten().reshape(1, -1) 

                    recuperada_1d, _, mejor_nombre = self.redes_hopfield[idx_red].recuperar_patron_mas_similar(ruidosa_1d, pasos=3)
                    
                    bloque_limpio = recuperada_1d.reshape(self.alto_zona, self.ancho_zona)
                    
                    # Pegar el parche en una imagen en blanco para crear la imagen de parches
                    imagen_stitched_2d[
                        i*self.alto_zona : (i+1)*self.alto_zona, 
                        j*self.ancho_zona : (j+1)*self.ancho_zona
                    ] = np.clip(bloque_limpio, 0, 255).astype(np.uint8)
                    
                    votos_nombres.append(mejor_nombre)

                    # Linea para matriz del medio
                    if mejor_nombre == self.nombre_original:
                        matriz_aciertos[i, j] = 1

                    idx_red += 1
            
            # Determinar el ganador en función de cuál tenga más parches
            nombre_ganador = Counter(votos_nombres).most_common(1)[0][0] 

            partes = nombre_ganador.split('_')
            name = " ".join(partes[:-1]) if len(partes) > 1 else nombre_ganador
            self.lbl_nombre_recup.configure(text=f"Ganador: {name}")

            # Buscamos la imagen completa (original) del ganador
            idx_ganador = self.lista_nombres.index(nombre_ganador)
            imagen_ganadora_2d = self.lista_imgs[idx_ganador].astype(np.uint8)

            # Mostrar la imagen ganadora
            img_recuperada_pil = Image.fromarray(imagen_ganadora_2d)
            self.mostrar_imagen(img_recuperada_pil, self.lbl_recup)

            #  Ahora le pasamos matriz_aciertos en lugar de imagen_ganadora_2d
            self.evaluar_y_mostrar_resultados(imagen_stitched_2d, matriz_aciertos)

    def evaluar_y_mostrar_resultados(self, imagen_stitched, matriz_aciertos):
        # Paleta de colores 
        color_ventana = "#242424"
        color_fondo = "#1E2733"
        color_hover = "#2C3A4A"
        color_borde = "#33B5E5"
        color_negro = "#0B0F14"
        color_texto = "#E6EDF3"

        # Recuento de parches que acertaron el voto
        total_parches = self.num_zonas * self.num_zonas
        parches_acertados = int(np.sum(matriz_aciertos))
        porcentaje_votos = parches_acertados / total_parches

        # Mapa de acierto local por píxeles de cada parche
        mapa_acierto = np.zeros((self.num_zonas, self.num_zonas))
        y_true_2d = (self.imagen_gris_original > 127).astype(int)
        y_pred_stitched_2d = (imagen_stitched > 127).astype(int)

        for i in range(self.num_zonas):
            for j in range(self.num_zonas):
                bloque_true = y_true_2d[i*self.alto_zona:(i+1)*self.alto_zona, j*self.ancho_zona:(j+1)*self.ancho_zona]
                bloque_pred = y_pred_stitched_2d[i*self.alto_zona:(i+1)*self.alto_zona, j*self.ancho_zona:(j+1)*self.ancho_zona]
                mapa_acierto[i, j] = np.sum(bloque_true == bloque_pred) / bloque_true.size

        # Paletas personalizadas
        cmap_aciertos = sns.color_palette([color_negro, color_borde])
        cmap_parches = sns.blend_palette(["#D9534F", color_hover, color_borde], as_cmap=True)

        # DIBUJAR los 3 resultados con fondo oscuro
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.8), facecolor=color_ventana)
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title("Métricas de Recuperación - Hopfield")

        # 1. Imagen de parches
        ax1.imshow(imagen_stitched, cmap='gray', vmin=0, vmax=255)
        ax1.set_title("Imagen de Parches", color=color_borde, fontsize=13, fontweight="bold", pad=12)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for spine in ax1.spines.values():
            spine.set_edgecolor(color_borde)
            spine.set_linewidth(2)

        # 2. Matriz binaria de parches acertados (azul = acierto, negro = fallo)
        sns.heatmap(
            matriz_aciertos, annot=False, cmap=cmap_aciertos, cbar=False,
            vmin=0, vmax=1, square=True,
            linewidths=1.2, linecolor=color_fondo,
            ax=ax2
        )
        ax2.set_facecolor(color_negro)
        ax2.set_title(
            f"Aciertos: {parches_acertados}/{total_parches} ({porcentaje_votos:.0%})",
            color=color_borde, fontsize=13, fontweight="bold", pad=12
        )
        ax2.set_xlabel("Azul: acierto   |   Oscuro: fallo", color=color_texto, fontsize=9, labelpad=8)
        ax2.set_xticks([])
        ax2.set_yticks([])
        for spine in ax2.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color_borde)
            spine.set_linewidth(1.5)

        # 3. Mapa de calor local de cada parche (píxeles)
        hm = sns.heatmap(
            mapa_acierto, annot=True, fmt=".0%", cmap=cmap_parches,
            cbar=True, vmin=0.3, vmax=1.0, square=True,
            linewidths=0.5, linecolor=color_ventana,
            annot_kws={"size": 7, "weight": "bold"},
            ax=ax3
        )
        ax3.set_facecolor(color_fondo)
        ax3.set_title(f"Acierto local de los Parches ({self.num_zonas}x{self.num_zonas})", color=color_borde, fontsize=13, fontweight="bold", pad=12)
        ax3.set_xticks([])
        ax3.set_yticks([])
        for spine in ax3.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color_borde)
            spine.set_linewidth(1.5)

        # Estilizar la barra de color lateral
        cbar = hm.collections[0].colorbar
        cbar.ax.yaxis.set_tick_params(color=color_texto, labelcolor=color_texto)
        cbar.outline.set_edgecolor(color_borde)
        cbar.outline.set_linewidth(1)

        plt.tight_layout()
        plt.show()

    def mostrar_imagen(self, img_pil, label):
        img_ctk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(200, 200))
        label.configure(image=img_ctk)
        label.image = img_ctk 

if __name__ == "__main__":
    ALTO, ANCHO = 250, 250 # Tamaño de las imágenes
    NUM_ZONAS = N # Matriz NxN de parches
    
    # Nº de píxeles por parche
    ALTO_ZONA = ALTO // NUM_ZONAS 
    ANCHO_ZONA = ANCHO // NUM_ZONAS
    
    directorio_base = os.path.dirname(os.path.abspath(__file__))
    ruta_dataset = os.path.join(directorio_base, "People")  # Introducir el dataset
    
    lista_imgs, lista_nombres, total_imgs = cargar_dataset(ruta_dataset, tamano=(ANCHO, ALTO))
    print(f"Memorizados {total_imgs} patrones")
    if total_imgs > 0:
        redes_entrenadas = []
        print(f"    Entrenando {N**2} sub-redes de Hopfield")
        cont = 0
        for i in range(NUM_ZONAS):
            for j in range(NUM_ZONAS):
                parches_zona = []
                
                # Metemos los parches de cada imagen (primero todos de la esquina de arriba a la izq de todas las imágenes y sucesivamente los demás)
                for img in lista_imgs:
                    parche = img[i*ALTO_ZONA:(i+1)*ALTO_ZONA, j*ANCHO_ZONA:(j+1)*ANCHO_ZONA] # Crea vectores de 25x25  
                    parches_zona.append(parche.flatten()) # Convierte estos vectores de 2D en una lista en 1D de 625 elementos
                """               
                parches_zona =  [ [pixl_1_img_1, pixl_2_img_1, ..., pixl_625_img_1],                
                                  [pixl_1_img_2, pixl_2_img_2, ..., pixl_625_img_2],
                                  ...
                                  [pixl_1_img_100, pixl_2_img_100, ..., pixl_625_img_100]]               
                 parches_zona = (Mxd) = [10^2 x 25^2] = [10^2 x (250/10)^2] = [parches^2 x (pixeles/parches)^2]                      
                """
                
                X_train_parche = np.array(parches_zona, dtype=np.float32) 
                
                red_parche = hopfield.ModernHopfieldNetwork() # Creamos un objeto de la clase del archivo "hopfield"
                print(f"Subred {cont+1}:") 
                cont = cont+1
                red_parche.entrenar(X_train_parche, lista_nombres) # Utilizamos la función "entrenar" del archivo hopfield
                redes_entrenadas.append(red_parche) 
                
        print("    Entrenamiento por parches completado")

        # Ajustes de la pantalla
        ctk.set_appearance_mode("dark") 
        root = ctk.CTk()
        root.geometry("850x450")
        
        # Enviamos la lista de imágenes enteras para que las pueda buscar luego
        app = HopfieldApp(root, redes_entrenadas=redes_entrenadas, lista_imgs=lista_imgs, lista_nombres=lista_nombres, alto=ALTO, ancho=ANCHO)
        root.mainloop()
    else:
        print(f"No se encontraron imágenes en: {ruta_dataset}")