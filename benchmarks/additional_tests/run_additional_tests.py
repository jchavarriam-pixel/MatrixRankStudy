"""Launch the additional study from Tk or the command line using the active Python environment."""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading


from experiment_design import ROOT, METHODS, default_plan, sizes


def load_plan(path):
    """Read a UTF-8 JSON design, accepting an optional byte-order mark."""
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def describe(plan):
    """Summarize the plan without starting a numerical experiment."""
    counts=sizes(plan)
    lines=[]
    for kind,title in [('temporal','Confirmación temporal'),('fiabilidad','Fiabilidad y escalado')]:
        p=plan[kind];s=counts[kind]
        lines.extend([title,
            'Métodos: '+', '.join(f'{m} ({METHODS[m]})' for m in p['methods']),
            'Dimensiones: '+', '.join(f'{m}x{n}' for m,n in p['shapes']),
            f'Semilla {p["seed"]}; {p["matrices"]} matrices por configuración; {p["sessions"]} sesiones.',
            f'{s["bases"]:,} matrices base; {s["matrices"]:,} entradas contando escalas; {s["calls"]:,} llamadas medidas.',''])
    lines.append('Escalas: '+', '.join(f'{s:g}' for s in plan['fiabilidad']['scales']))
    lines.append('Las sesiones y las escalas no se cuentan como matrices base independientes.')
    lines.append('Generación, SVD diagnósticas y calentamientos quedan fuera del cronómetro.')
    return '\n'.join(lines)


def gui(plan_path,output):
    """Open the additional study window and handle progress on the Tk thread."""
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    window=tk.Tk();window.title('Confirmación adicional del artículo de rango');window.geometry('1000x790')
    frame=ttk.Frame(window,padding=14);frame.pack(fill='both',expand=True)
    plan_var=tk.StringVar(value=str(plan_path));output_var=tk.StringVar(value=str(output))
    mode=tk.StringVar(value='ambas');hours=tk.StringVar(value='12');minutes=tk.StringVar(value='0')
    process=None;messages=queue.Queue();closing=False;active_output=None
    ttk.Label(frame,text='Finalistas: estabilidad temporal y fiabilidad numérica',font=('Segoe UI',13,'bold')).pack(anchor='w')
    for title,var,is_plan in [('Plan JSON',plan_var,True),('Carpeta de resultados',output_var,False)]:
        row=ttk.Frame(frame);row.pack(fill='x',pady=5)
        ttk.Label(row,text=title,width=22).pack(side='left')
        ttk.Entry(row,textvariable=var).pack(side='left',fill='x',expand=True)
        def choose(v=var,p=is_plan):
            """Select a path for the run."""
            result=filedialog.askopenfilename(filetypes=[('Plan','*.json')]) if p else filedialog.askdirectory()
            if result:v.set(result)
        ttk.Button(row,text='Examinar',command=choose).pack(side='left',padx=5)
    options=ttk.Frame(frame);options.pack(fill='x',pady=8)
    ttk.Label(options,text='Ejecutar').pack(side='left')
    ttk.Combobox(options,textvariable=mode,values=['ambas','temporal','fiabilidad'],state='readonly',width=14).pack(side='left',padx=5)
    ttk.Label(options,text='Pausar tras horas (0: ilimitado)').pack(side='left')
    ttk.Entry(options,textvariable=hours,width=7).pack(side='left',padx=5)
    ttk.Label(options,text='Excel cada minutos (0: al terminar sesión/pausar)').pack(side='left')
    ttk.Entry(options,textvariable=minutes,width=7).pack(side='left',padx=5)
    text=tk.Text(frame,height=17,wrap='word');text.pack(fill='x')
    def preview():
        """Show plan dimensions and projected workload."""
        try:content=describe(load_plan(plan_var.get()))
        except Exception as exc:messagebox.showerror('Plan',str(exc));return
        text.configure(state='normal');text.delete('1.0','end');text.insert('end',content);text.configure(state='disabled')
    preview()
    ttk.Label(frame,text='Pausar descarta sólo el bloque parcial. Iniciar nuevamente reanuda lo pendiente. '
        'Horas y frecuencia de Excel pueden cambiarse al reanudar.',wraplength=960).pack(anchor='w',pady=7)
    actions=ttk.Frame(frame);actions.pack(fill='x')
    status=tk.StringVar(value='Preparado. No se ha iniciado ninguna medición.')
    ttk.Label(frame,textvariable=status,wraplength=960).pack(anchor='w',pady=6)
    log=tk.Text(frame,height=10,wrap='word');log.pack(fill='both',expand=True)

    def start(export_only=False):
        """Start the selected work with its current settings."""
        nonlocal process,active_output
        if process and process.poll() is None:return
        try:
            h=float(hours.get());interval=float(minutes.get())
            import math
            if not all(math.isfinite(x) and x>=0 for x in (h,interval)):raise ValueError('Tiempos finitos no negativos.')
            load_plan(plan_var.get())
        except Exception as exc:messagebox.showerror('Configuración',str(exc));return
        active_output=Path(output_var.get()).resolve()
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--plan',plan_var.get(),
                 '--output',str(active_output),'--hours',str(h),'--excel-minutes',str(interval)]
        command+=['--export'] if export_only else ['--run',mode.get()]
        env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONUTF8']='1'
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',env=env,cwd=ROOT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        current=process
        def read():
            """Read child process output without blocking the Tk event loop."""
            for line in current.stdout:messages.put(line.rstrip())
            current.stdout.close();current.wait();messages.put(f'Proceso terminado, código {current.returncode}.')
        threading.Thread(target=read,daemon=True).start()
        start_button.configure(state='disabled');export_button.configure(state='disabled')
        status.set('Exportando...' if export_only else 'Ejecutando; puedes solicitar pausa.')

    def pause():
        """Request a pause after the current work unit."""
        if process and process.poll() is None and active_output:
            active_output.mkdir(parents=True,exist_ok=True)
            (active_output/'pausar.solicitud').write_text('Pausa solicitada desde el formulario.',encoding='utf-8')
            status.set('Pausa solicitada: esperando guardar el avance y exportar el informe.')

    def close():
        """Release resources owned by this component."""
        nonlocal closing
        if process and process.poll() is None:
            closing=True;pause()
        else:window.destroy()

    def poll():
        """Read queued events on the GUI thread and schedule the next update."""
        while not messages.empty():
            line=messages.get_nowait();log.insert('end',line+'\n');log.see('end');status.set(line)
            if int(log.index('end-1c').split('.')[0])>160:log.delete('1.0','30.0')
        if process and process.poll() is not None:
            start_button.configure(state='normal');export_button.configure(state='normal')
            if closing:window.destroy();return
        window.after(150,poll)

    start_button=ttk.Button(actions,text='Iniciar / reanudar',command=start);start_button.pack(side='left',padx=4)
    ttk.Button(actions,text='Pausar',command=pause).pack(side='left',padx=4)
    export_button=ttk.Button(actions,text='Exportar Excel',command=lambda:start(True));export_button.pack(side='left',padx=4)
    ttk.Button(actions,text='Releer plan',command=preview).pack(side='left',padx=4)
    window.protocol('WM_DELETE_WINDOW',close);poll();window.mainloop()


def main():
    """Parse the requested operation and dispatch it outside the timed region."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=ROOT/'additional_plan.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--run',choices=['ambas','temporal','fiabilidad'])
    parser.add_argument('--hours',type=float,default=12)
    parser.add_argument('--excel-minutes',type=float,default=0)
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    if os.name=='nt':

        ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002|0x8000)
    if args.describe:
        print(describe(load_plan(args.plan)));return
    if args.export:
        from additional_runner import output_lock
        from additional_report import export_results
        with output_lock(args.output):print(export_results(args.output))
        return
    if args.run:
        import faulthandler
        faulthandler.enable()
        from additional_runner import run
        kinds=('fiabilidad','temporal') if args.run=='ambas' else (args.run,)
        args.output.mkdir(parents=True,exist_ok=True)
        with (args.output/'run.log').open('a',encoding='utf-8',buffering=1) as logfile:
            def progress(message):
                """Relay progress without changing the measured call."""
                print(message,flush=True);logfile.write(str(message)+'\n')
            try:
                progress(describe(load_plan(args.plan)))
                result=run(load_plan(args.plan),args.output,kinds,args.hours,args.excel_minutes,progress)
                progress(json.dumps(result,ensure_ascii=False))
            except Exception:
                import traceback
                logfile.write(traceback.format_exc());raise
        return
    gui(args.plan,args.output)


if __name__=='__main__':
    mp.freeze_support()
    main()
