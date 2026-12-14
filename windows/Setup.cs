using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Windows.Forms;

sealed class Setup : Form {
    static readonly Assembly Bundle = Assembly.GetExecutingAssembly();
    static readonly string Wheel = Bundle.GetManifestResourceNames().Single(s => s.EndsWith(".whl"));
    static readonly string Version = Wheel.Split('-')[1];
    static readonly string EnvironmentDir = "env-" + Version;
    static readonly string Home = Path.Combine(Environment.GetFolderPath(
        Environment.SpecialFolder.LocalApplicationData), "Programs", "Transcriber");
    readonly Button install = new Button { Text = "Установить", Width = 190, Height = 40 };
    readonly CheckBox cpu = new CheckBox { Text = "Только CPU", AutoSize = true };
    readonly ProgressBar bar = new ProgressBar { Width = 480, Maximum = 5 };
    readonly Label status = new Label { Width = 480, Height = 65 };
    bool running, ready;

    Setup() {
        Text = "Transcriber " + Version;
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("Segoe UI", 10);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(540, 365);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        var panel = new FlowLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(24),
            FlowDirection = FlowDirection.TopDown, WrapContents = false };
        panel.Controls.Add(new Label { Text = "Установка Transcriber", Height = 42,
            Width = 480, Font = new Font("Segoe UI", 16, FontStyle.Bold) });
        panel.Controls.Add(new Label { Width = 480, Height = 76,
            Text = "Python и библиотеки установятся для текущего пользователя. " +
            "Понадобится интернет и несколько гигабайт на диске. Модели можно скачать после установки." });
        panel.Controls.Add(cpu);
        panel.Controls.Add(bar);
        panel.Controls.Add(status);
        panel.Controls.Add(install);
        Controls.Add(panel);
        status.Text = Nvidia() ? "Обнаружена NVIDIA. Будет установлена версия CUDA." :
                                "Будет установлена версия для CPU.";
        FormClosing += (s,e) => { if (running) e.Cancel = true; };
        if (Directory.Exists(Home) && Directory.GetDirectories(Home, "env*").Length > 0) {
            install.Text = "Обновить";
            status.Text = "Обновление сохранит ваши записи, настройки и скачанные модели.";
        }
        install.Click += (s,e) => {
            if (ready) {
                Process.Start(new ProcessStartInfo(Path.Combine(Home, EnvironmentDir, "Scripts", "pythonw.exe"),
                    "-I -m transcriber.launcher") { WorkingDirectory = Home });
                Close();
                return;
            }
            bool useCpu = cpu.Checked || !Nvidia();
            running = true;
            install.Enabled = cpu.Enabled = false;
            var worker = new BackgroundWorker { WorkerReportsProgress = true };
            worker.DoWork += (sender,args) => Install(Home, useCpu, true, worker.ReportProgress);
            worker.ProgressChanged += (sender,args) => {
                bar.Value = args.ProgressPercentage;
                status.Text = (string)args.UserState;
            };
            worker.RunWorkerCompleted += (sender,args) => {
                running = false;
                ready = args.Error == null;
                install.Enabled = true;
                cpu.Enabled = !ready;
                install.Text = ready ? "Открыть Transcriber" : "Повторить";
                status.Text = ready ? "Готово. Ярлык добавлен на рабочий стол." :
                    "Ошибка установки. " + args.Error.Message;
                if (!ready && File.Exists(Path.Combine(Home, "install.log")))
                    Process.Start(Path.Combine(Environment.SystemDirectory, "notepad.exe"),
                        Quote(Path.Combine(Home, "install.log")));
            };
            worker.RunWorkerAsync();
        };
    }

    static bool Nvidia() {
        return File.Exists(Path.Combine(Environment.SystemDirectory, "nvidia-smi.exe")) ||
            File.Exists(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"));
    }

    static string Quote(string value) { return "\"" + value + "\""; }

    static void Run(string root, string exe, string args) {
        var info = new ProcessStartInfo(Path.Combine(root, exe), args) {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        info.EnvironmentVariables["PYTHONUTF8"] = "1";
        info.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = Path.Combine(root, "python");
        info.EnvironmentVariables["UV_NO_CONFIG"] = "1";
        using (var log = File.AppendText(Path.Combine(root, "install.log")))
        using (var proc = new Process { StartInfo = info }) {
            log.AutoFlush = true;
            DataReceivedEventHandler write = (s,e) => {
                if (e.Data != null) lock(log) log.WriteLine(e.Data);
            };
            proc.OutputDataReceived += write;
            proc.ErrorDataReceived += write;
            proc.Start();
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
            proc.WaitForExit();
            if (proc.ExitCode != 0) throw new Exception("См. install.log (" + proc.ExitCode + ").");
        }
    }

    static void Install(string root, bool useCpu, bool shortcut, Action<int,object> progress) {
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "install.log"), "Transcriber " + Version + "\n");
        foreach (var name in Bundle.GetManifestResourceNames())
            using (var data = Bundle.GetManifestResourceStream(name))
            using (var file = File.Create(Path.Combine(root, name))) data.CopyTo(file);
        progress(0, "1 из 5 · Подготовка Python 3.12");
        if (!File.Exists(Path.Combine(root, EnvironmentDir, "Scripts", "python.exe")))
            Run(root, "uv.exe", "venv --managed-python --python 3.12 " + EnvironmentDir);
        string py = Path.Combine(EnvironmentDir, "Scripts", "python.exe");
        string pip = "pip install --python " + py + " ";
        string variant = useCpu ? "cpu" : "cu128";
        progress(1, "2 из 5 · Загрузка PyTorch " + variant + ". Это самый долгий этап.");
        Run(root, "uv.exe", pip + "torch==2.8.0+" + variant + " torchaudio==2.8.0+" + variant +
            " --index-url https://download.pytorch.org/whl/" + variant);
        progress(2, "3 из 5 · Установка Transcriber и библиотек");
        Run(root, "uv.exe", pip + "--reinstall-package transcriber " + Quote(Wheel));
        progress(3, "4 из 5 · Проверка окружения");
        string command = Path.Combine(EnvironmentDir, "Scripts", "transcribe.exe");
        Run(root, command, "--check");
        progress(4, "5 из 5 · Создание ярлыка");
        if (shortcut) Run(root, command, "--install-shortcut");
        progress(5, "Готово");
    }

    [STAThread]
    static int Main(string[] args) {
        bool owner;
        using (var mutex = new Mutex(true, @"Local\TranscriberWindowsSetup", out owner)) {
            if (!owner) return 2;
            if (args.Length == 1 && (args[0] == "--test-install" || args[0] == "--test-cuda")) {
                bool cpuTest = args[0] == "--test-install";
                string root = Path.Combine(Path.GetDirectoryName(Bundle.Location),
                    cpuTest ? "test-install" : "test-cuda");
                try { Install(root, cpuTest, false, (i,s) => {}); return 0; }
                catch (Exception ex) {
                    if (Directory.Exists(root))
                        File.AppendAllText(Path.Combine(root,"install.log"),ex.ToString());
                    return 1;
                }
            }
            Application.EnableVisualStyles();
            Application.Run(new Setup());
            return 0;
        }
    }
}
