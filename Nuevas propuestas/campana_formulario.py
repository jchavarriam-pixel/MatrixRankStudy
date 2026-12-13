"""Configure campaign stages in Tk. Submit plans to the background runner and poll progress from the GUI thread."""
import json
from pathlib import Path
import queue
import threading


def launch_campaign(parent, methods, families):
    """Open the multi-stage planner, including plan import and restart controls."""
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from campana_nocturna import (default_plan, normalize_external_lup_names,
                                  validate_plan, estimate, run_campaign)
    from comparador_rango_interfaz import build_method_selector, fixed_shapes
    from experimento_10_matrices import method_registry
    available = [n for n, _, _ in method_registry()]
    if not methods or not families:
        messagebox.showerror('Selección vacía', 'Seleccione métodos y familias en el formulario principal.', parent=parent)
        return
    plan = default_plan(methods, families)
    window = tk.Toplevel(parent)
    window.title('Campaña nocturna · guardar y reanudar')
    window.geometry('1000x820')
    window.transient(parent)
    window.grab_set()
    canvas = tk.Canvas(window, highlightthickness=0)
    scroll = ttk.Scrollbar(window, orient='vertical', command=canvas.yview)
    scroll.pack(side='right', fill='y'); canvas.pack(fill='both', expand=True)
    canvas.configure(yscrollcommand=scroll.set)
    body = ttk.Frame(canvas, padding=12)
    item = canvas.create_window((0,0), window=body, anchor='nw')
    body.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))
    ttk.Label(body, text='Etapas independientes, repeticiones temporales y avance recuperable',
              font=('Segoe UI',13,'bold')).pack(anchor='w')
    ttk.Label(body, text=f'{len(methods)} métodos y {len(families)} familias heredados del formulario principal. '
              'Confirmación y escalabilidad usan la selección de finalistas, inicialmente los mismos métodos. '
              'No se eligen ganadores automáticamente.', wraplength=920).pack(anchor='w', pady=8)
    values = {k: tk.StringVar(window, str(plan[k])) for k in
              ('seed','repetitions','warmup','threads','timeout_seconds','snapshot_minutes')}
    values['max_hours'] = tk.StringVar(window,'8')
    sleep = tk.BooleanVar(window,True)
    grid = ttk.LabelFrame(body,text='Ejecución',padding=8); grid.pack(fill='x')
    fields = [('Semilla maestra','seed'),('Repeticiones por matriz/método','repetitions'),
              ('Calentamientos','warmup'),('Hilos BLAS','threads'),('Límite por llamada (s)','timeout_seconds'),
              ('Excel cada N minutos (0: sólo etapas/final)','snapshot_minutes'),('Pausar tras N horas (0: sin límite)','max_hours')]
    for i,(label,key) in enumerate(fields):
        row,col = divmod(i,2)
        ttk.Label(grid,text=label).grid(row=row,column=col*2,sticky='w',padx=4,pady=4)
        ttk.Entry(grid,textvariable=values[key],width=12).grid(row=row,column=col*2+1,sticky='w',padx=8)
    ttk.Checkbutton(grid,text='Impedir suspensión automática de Windows mientras se ejecuta',variable=sleep).grid(
        row=4,column=0,columnspan=4,sticky='w')
    stage_vars=[]
    for stage in plan['stages']:
        box=ttk.LabelFrame(body,text=stage['name'],padding=8);box.pack(fill='x',pady=5)
        v=dict(enabled=tk.BooleanVar(window,True), matrices=tk.StringVar(window,str(stage['matrices'])),
               shapes=tk.StringVar(window,','.join(f'{m}x{n}' for m,n in stage['shapes'])),
               fractions=tk.StringVar(window,'0.1,0.5,0.9,1.0'))
        stage_vars.append((stage,v))
        ttk.Checkbutton(box,text='Incluir etapa',variable=v['enabled']).grid(row=0,column=0,sticky='w')
        ttk.Label(box,text='Matrices por familia, tamaño y fracción').grid(row=0,column=1,sticky='e')
        ttk.Entry(box,textvariable=v['matrices'],width=8).grid(row=0,column=2,padx=5)
        ttk.Label(box,text='Dimensiones').grid(row=1,column=0,sticky='w')
        ttk.Entry(box,textvariable=v['shapes']).grid(row=1,column=1,columnspan=2,sticky='ew',pady=3)
        ttk.Label(box,text='Fracciones de rango').grid(row=2,column=0,sticky='w')
        ttk.Entry(box,textvariable=v['fractions']).grid(row=2,column=1,columnspan=2,sticky='ew')
        box.columnconfigure(1,weight=1)
    ttk.Label(body,text='Las fracciones se aplican sólo a las tres familias con rango prescrito. '
              'Pascal se omite por defecto en escalabilidad; las entradas no finitas de cualquier etapa '
              'se registran como exclusiones comunes antes de medir.',wraplength=920).pack(anchor='w',pady=5)
    finalists=list(methods)
    def select_finalists():
        """Collect the method subset requested for subsequent stages."""
        popup=tk.Toplevel(window);popup.title('Métodos de confirmación y escalabilidad');popup.geometry('980x700')
        popup.transient(window);popup.grab_set()
        container=ttk.Frame(popup,padding=10);container.pack(fill='both',expand=True)
        choices=build_method_selector(container,available)
        for name,v in choices.items():v.set(name in finalists)
        def accept():
            """Commit the current choice of methods to the form."""
            finalists[:] = [n for n,v in choices.items() if v.get()]
            popup.destroy();window.grab_set();update_estimate()
        ttk.Button(container,text='Aplicar selección',command=accept).pack(pady=5)
    ttk.Button(body,text='Elegir métodos para confirmación y escalabilidad…',command=select_finalists).pack(anchor='w',pady=6)
    output=tk.StringVar(window,str(Path(__file__).with_name('resultados_campana_nocturna.xlsx')))
    output_row=ttk.Frame(body);output_row.pack(fill='x')
    ttk.Label(output_row,text='Excel').pack(side='left')
    ttk.Entry(output_row,textvariable=output).pack(side='left',fill='x',expand=True,padx=6)
    ttk.Button(output_row,text='Examinar',command=lambda: output.set(filedialog.asksaveasfilename(
        parent=window,defaultextension='.xlsx',filetypes=[('Excel','*.xlsx')]) or output.get())).pack(side='right')
    estimate_text=tk.StringVar(window)
    ttk.Label(body,textvariable=estimate_text,wraplength=920).pack(anchor='w',pady=8)
    def collect():
        """Build a plan from the current form without starting a worker."""
        result={k:int(values[k].get()) for k in ('seed','repetitions','warmup','threads')}
        result.update({k:float(values[k].get()) for k in ('timeout_seconds','snapshot_minutes','max_hours')})
        result['prevent_sleep']=sleep.get()
        result['stages']=[]
        for base,v in stage_vars:
            if not v['enabled'].get():continue
            stage=dict(base)
            stage.update(matrices=int(v['matrices'].get()),shapes=fixed_shapes(v['shapes'].get()),
                         fractions=[float(x.strip()) for x in v['fractions'].get().split(',') if x.strip()])
            if stage['name'] in ('Confirmacion','Escalabilidad'):stage['methods']=list(finalists)
            result['stages'].append(stage)
        validate_plan(result,available)
        if result['max_hours']<0:raise ValueError('Horas no negativas.')
        return result
    def update_estimate():
        """Recompute projected work when a design parameter changes."""
        try:
            matrices,calls=estimate(collect())
            estimate_text.set(f'Plan: {matrices:,} matrices y {calls:,} llamadas medidas. '
                              'La duración depende de los métodos: puede requerir varias noches. '
                              'Cada llamada queda guardada; pausar conserva lo completado.')
        except Exception as exc:estimate_text.set(str(exc))
    def load_plan():
        """Read a UTF-8 JSON design, accepting an optional byte-order mark."""
        file=filedialog.askopenfilename(parent=window,filetypes=[('Plan JSON','*.json')])
        if not file:return
        try:
            loaded=normalize_external_lup_names(json.loads(Path(file).read_text(encoding='utf-8')))
            validate_plan(loaded,available)
            names={s['name'] for s,_ in stage_vars}
            if any(s['name'] not in names for s in loaded['stages']):
                raise ValueError('El formulario admite las cuatro etapas estándar; use CLI para etapas con otros nombres.')
            for key,v in values.items():v.set(str(loaded.get(key,0)))
            sleep.set(loaded.get('prevent_sleep',False))
            by_name={s['name']:s for s in loaded['stages']}
            for base,v in stage_vars:
                entry=by_name.get(base['name']);v['enabled'].set(entry is not None)
                if entry:
                    base.update(entry)
                    v['matrices'].set(str(entry['matrices']))
                    v['shapes'].set(','.join(f'{m}x{n}' for m,n in entry['shapes']))
                    v['fractions'].set(','.join(map(str,entry['fractions'])))
            later=[s for s in loaded['stages'] if s['name'] in ('Confirmacion','Escalabilidad')]
            if later:
                if any(s['methods']!=later[0]['methods'] for s in later):
                    raise ValueError('Este plan usa finalistas distintos por etapa; ejecútelo mediante CLI.')
                finalists[:]=later[0]['methods']
            if file.endswith('.plan.json'):output.set(file[:-10]+'.xlsx')
            update_estimate()
        except Exception as exc:messagebox.showerror('Plan inválido',str(exc),parent=window)
    actions=ttk.Frame(body);actions.pack(fill='x',pady=8)
    ttk.Button(actions,text='Calcular tamaño del plan',command=update_estimate).pack(side='left')
    load_button=ttk.Button(actions,text='Cargar plan para reanudar…',command=load_plan);load_button.pack(side='left',padx=5)
    status=tk.StringVar(window,'Listo; aún no se ha iniciado ninguna prueba.')
    progress=tk.DoubleVar(window,0)
    ttk.Progressbar(body,variable=progress,maximum=100).pack(fill='x',pady=6)
    ttk.Label(body,textvariable=status,wraplength=920).pack(anchor='w')
    stop=threading.Event();messages=queue.Queue();state={'running':False,'closing':False}
    def start():
        """Start the selected work with its current settings."""
        try:
            spec=collect();destination=Path(output.get())
            if destination.suffix.lower()!='.xlsx':raise ValueError('La salida debe terminar en .xlsx.')
        except Exception as exc:
            messagebox.showerror('Configuración inválida',str(exc),parent=window);return
        stop.clear();state['running']=True;run_button.config(state='disabled');load_button.config(state='disabled')
        pause_button.config(state='normal')
        def work():
            """Run the campaign in the background and report status through the queue."""
            try:
                result=run_campaign(spec,destination,lambda d,t,s: messages.put(('progress',(d,t,s))),stop)
                messages.put(('done',result))
            except Exception as exc:messages.put(('error',str(exc)))
        threading.Thread(target=work,daemon=False).start()
    run_button=ttk.Button(actions,text='Iniciar / reanudar campaña',command=start);run_button.pack(side='right')
    pause_button=ttk.Button(actions,text='Pausar y exportar',command=stop.set,state='disabled');pause_button.pack(side='right',padx=5)
    def poll():
        """Read queued events on the GUI thread and schedule the next update."""
        latest=None
        while True:
            try:kind,data=messages.get_nowait()
            except queue.Empty:break
            if kind=='progress':latest=data
            else:
                latest=None;state['running']=False
                run_button.config(state='normal');load_button.config(state='normal');pause_button.config(state='disabled')
                status.set(f'{data["status"]}: {data["done"]:,}/{data["total"]:,}. Excel: {data["excel"]}. {data["export_error"] or ""} Avance: {data["database"]}' if kind=='done' else f'Error: {data}. El avance guardado se conserva.')
                if kind=='error':messagebox.showerror('Campaña detenida',data,parent=window)
        if latest:
            d,t,s=latest;progress.set(100*d/max(1,t));status.set(s)
        if state['closing'] and not state['running']:
            window.destroy();return
        window.after(200,poll)
    def close():
        """Release resources owned by this component."""
        if state['running']:
            state['closing']=True;stop.set();status.set('Pausando y exportando antes de cerrar…')
        else:window.destroy()
    window.protocol('WM_DELETE_WINDOW',close)
    window.bind('<Destroy>',lambda e: stop.set() if e.widget==window else None)
    update_estimate();poll()
