import torch
import torch.nn as nn
import numpy as np

class ModernHopfieldNetwork(nn.Module):
    def __init__(self, beta=500.0):
        super(ModernHopfieldNetwork, self).__init__()
        self.beta = beta 
        self.memory = None
        self.patrones_originales = None 
        self.nombres = None  

    def entrenar(self, imagenes, nombres=None):
        if isinstance(imagenes, np.ndarray):
            imagenes = torch.tensor(imagenes, dtype=torch.float32) # Convierte el vector de las imágenes (numpy) en un tensor de Pytorch

        # Guardamos   
        self.patrones_originales = imagenes
        self.nombres = nombres 
        
        imagenes_bipolares = (imagenes / 127.5) - 1.0 # Convertir las imágenes a un valor entre -1 y 1
        self.memory = imagenes_bipolares / (torch.norm(imagenes_bipolares, dim=1, keepdim=True) + 1e-8)  # Lo convertimos en un vector unitario (el +1e-8 es para que, si hay algún pixel=0 da error)
        print(f" Entrenamiento completado")

    def recuperar_patron_mas_similar(self, imagen_con_ruido, pasos=3):
        if isinstance(imagen_con_ruido, np.ndarray):
            imagen_con_ruido = torch.tensor(imagen_con_ruido, dtype=torch.float32) # Lo mismo de arriba

        # Si la entrada es de 1 dimensión; lo convertimos a un vector 1xN para poder seguir operando
        if imagen_con_ruido.ndim == 1:
            imagen_con_ruido = imagen_con_ruido.unsqueeze(0) 

        # Igual que antes; convertimos las imágenes a un valor entre -1 y 1 y pasamos ese vector a ser unitario
        xi = (imagen_con_ruido / 127.5) - 1.0
        xi = xi / (torch.norm(xi, dim=1, keepdim=True) + 1e-8)

        atencion = None
        for _ in range(pasos):
            # Multiplicamos la imágen borrosa por la traspuesta del vector de la memoria (ambos son unitarios; así que es como multiplicar por el coseno del ángulo)
            similitud = torch.matmul(xi, self.memory.T) 
            
            # Aplicamos la función softmax. Como beta es muy grande, los patrones más similares tendrán valores más similares a 1 mientras que los
            # patrones más distintos tendrán valores cercanos a 0
            atencion = torch.softmax(self.beta * similitud, dim=1)
            
            # Ahora utilizamos la multiplicación entre la memoria y el nuevo vector para volver a realizar este bucle
            xi = torch.matmul(atencion, self.memory)

        # Utilizamos el vector calculado para dar probabilidades a los patrones originales
        imagen_recuperada = torch.matmul(atencion, self.patrones_originales)
        
        # Extraer el mejor índice 
        mejor_indice = torch.argmax(atencion[0]).item()
        mejor_imagen = self.patrones_originales[mejor_indice].numpy()

        # Extraer el mejor nombre
        mejor_nombre = None
        if self.nombres is not None:
            mejor_nombre = self.nombres[mejor_indice]

        return imagen_recuperada.numpy(), mejor_imagen, mejor_nombre