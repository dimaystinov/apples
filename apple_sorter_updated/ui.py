from tkinter import Label, Frame
from tkinter import ttk


def create_ui(root):
    """
    ui
    """
    root.geometry("800x600")
    root.title("Обработка фотографий яблок")
    root.configure(bg='#001f3f')

    style = ttk.Style()
    style.theme_use('alt')

    style.configure('Fancy.TButton',
                    font=('Arial', 14, 'bold'),
                    padding=12,
                    relief='raised',
                    borderwidth=2,
                    foreground='white',
                    background='#4CAF50')
    style.map('Fancy.TButton',
              background=[('active', '#45a049'), ('pressed', '#2e7d32')],
              foreground=[('active', 'white'), ('pressed', 'white')])

    style.configure('Custom.TLabel',
                    font=('Helvetica', 12),
                    background='#f0f0f0')

    photo_label = Label(root, bg="#ffffff")
    photo_label.pack(pady=10)

    button_frame = Frame(root)
    button_frame.pack(pady=10)

    btn_good = ttk.Button(button_frame, text="Хорошее", style='Fancy.TButton')
    btn_bad = ttk.Button(button_frame, text="Плохое", style='Fancy.TButton')
    btn_reload = ttk.Button(button_frame, text="Загрузить новый архив", style='Fancy.TButton')
    btn_save = ttk.Button(button_frame, text="Сохранить", style='Fancy.TButton')

    btn_good.pack(side='left', padx=10)
    btn_bad.pack(side='left', padx=10)
    btn_reload.pack(side='left', padx=10)
    btn_save.pack(side='left', padx=10)

    return {
        'photo_label': photo_label,
        'btn_good': btn_good,
        'btn_bad': btn_bad,
        'btn_reload': btn_reload,
        'btn_save': btn_save
    }