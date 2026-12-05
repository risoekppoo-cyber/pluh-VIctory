using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows.Forms;
using System.Xml.Linq;

internal sealed class Launcher : Form
{
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    static readonly string Downloads = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads");
    static readonly string Home = Path.Combine(Local, "VIctory-Pluh");
    static readonly string Settings = Path.Combine(Home, "launcher.xml");
    const string FidelityPreset = "Fidelity   /   1080p";
    // From the RTX 5080 Series S exp30 profile, plus the two fidelity switches. JOIN_PARTS=8 /
    // JOIN_LISTS=64 improved median FPS in two workload-matched runs. DLSS uses preset K.
    // TABLE_MEMO_SLOTS is left out: it made whole frames flicker darker for a frame (lighting) and
    // textures blip, with no frame-time gain (docs/findings.md).
    // SPLIT_DISPATCH=1: at a 2560x1440 scene a lighting pass asks for more than 65,535 groups,
    // which the card cuts off (a garbage band at the bottom and blue patches; docs/findings.md).
    static readonly string[] FidelitySwitches = {
        "D3D12_DRED=light", "WINDOWS_BAR_MB=1024", "FRONT_FAST=1", "BAR_POOL_FIT=1",
        "NOTES_QUICK=1", "PLUH_COMPARE_BATCH=1", "RESIDENCY_POOL=1", "HEAP_SYNC_FAST=1",
        "SUBMIT_FAST=1", "WC_NO_BACK=1", "WC_NO_BACK_MIN_KB=64", "REFRESH_NAMED=1",
        "FAST_PREP=1", "TABLE_MEMO=1", "LIST_HOLD=1",
        "HELPER_PRIORITY=1", "JOIN_PARTS=8", "JOIN_LISTS=64", "DLSS_PRESET=k", "PLACED_ORDER=1",
        "PLACED_READS=1", "LATE_WAIT_LISTS=512", "SEND_BAR=1", "INDIRECT_BATCH=2",
        "SPLIT_DISPATCH=1", "WIDE_THREADS=5", "THIN_THREADS=4", "AHEAD_GAP_KB=512",
        "SYNC_JOIN=1", "ECL_JOIN=1", "ASYNC_SEND=1", "SUBMIT_FRAMES=2", "ASYNC_SWEEP=1",
        "HEAP_SWEEP_FAST=1", "LIST_VIEWS_KEEP=1", "WAVE_PAIRS_ONE=1", "DLSS_ORDERED_PLANES=1",
    };
    readonly TextBox game = new TextBox(), sdk = new TextBox();
    readonly ComboBox profile = Choice("Performance   /   1080p", "Balanced   /   1080p", "Quality   /   4K", "RTX 5080   /   1080p", "RTX 5080 Extreme   /   1080p (experimental)", FidelityPreset);
    readonly ComboBox cap = Choice("Uncapped", "60", "30");
    readonly ComboBox frames = Choice("Off", "2x", "3x");
    readonly CheckBox batch = new CheckBox { Text = "Batch GPU readbacks (experimental)", Checked = false, AutoSize = true };
    readonly CheckBox preload = new CheckBox { Text = "Preload shaders before play", AutoSize = true };
    readonly Label status = new Label { AutoEllipsis = true, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft };
    readonly Button play = new Button { Text = "Play", Width = 120, Height = 36 };
    readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 2000 };
    Process child;

    static ComboBox Choice(params string[] values)
    {
        var box = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Dock = DockStyle.Fill };
        box.Items.AddRange(values);
        box.SelectedIndex = 0;
        return box;
    }

    static string GuessGame()
    {
        string configured = Environment.GetEnvironmentVariable("VICTORY_GAME_DIR");
        if (Directory.Exists(configured)) return Path.Combine(configured, "game_scarlett_master.exe");
        if (!Directory.Exists(Downloads)) return "";
        var matches = Directory.GetDirectories(Downloads, "GTA6*")
            .Select(d => Path.Combine(d, "game_scarlett_master.exe")).Where(File.Exists).Take(2).ToArray();
        return matches.Length == 1 ? matches[0] : "";
    }

    static string GuessSdk()
    {
        string rel = Path.Combine("nvidia-sdk", "Streamline", "bin", "x64");
        string[] candidates = { Environment.GetEnvironmentVariable("VICTORY_STREAMLINE_DIR"),
            Path.Combine(Root, rel), Path.Combine(Local, "victory", rel),
            Path.Combine(Downloads, "Whiplash-RTX5080", "Whiplash-RTX5080", rel) };
        return candidates.FirstOrDefault(p => !String.IsNullOrEmpty(p) && File.Exists(Path.Combine(p, "sl.interposer.dll"))) ?? "";
    }

    public Launcher()
    {
        Text = "VIctory-Pluh";
        Font = new Font("Segoe UI", 10);
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(635, 398);
        MinimumSize = new Size(625, 425);
        AutoScaleMode = AutoScaleMode.Dpi;
        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(18), ColumnCount = 3, RowCount = 9 };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 135));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 86));
        Controls.Add(layout);
        var title = new Label { Text = "VIctory-Pluh", Font = new Font(Font.FontFamily, 21, FontStyle.Bold), Dock = DockStyle.Fill };
        layout.Controls.Add(title, 0, 0);
        layout.SetColumnSpan(title, 3);
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 52));
        AddRow(layout, 1, "Game executable", game);
        AddRow(layout, 2, "Streamline folder", sdk);
        AddRow(layout, 3, "Graphics", profile);
        AddRow(layout, 4, "Rendered FPS cap", cap);
        AddRow(layout, 5, "Frame generation", frames);
        var gameBrowse = new Button { Text = "Browse...", Dock = DockStyle.Fill };
        gameBrowse.Click += delegate {
            using (var d = new OpenFileDialog { Filter = "Game executable (*.exe)|*.exe", CheckFileExists = true })
                if (d.ShowDialog(this) == DialogResult.OK) game.Text = d.FileName;
        };
        var sdkBrowse = new Button { Text = "Browse...", Dock = DockStyle.Fill };
        sdkBrowse.Click += delegate {
            using (var d = new FolderBrowserDialog { Description = "Select the folder containing sl.interposer.dll", SelectedPath = sdk.Text })
                if (d.ShowDialog(this) == DialogResult.OK) sdk.Text = d.SelectedPath;
        };
        layout.Controls.Add(gameBrowse, 2, 1);
        layout.Controls.Add(sdkBrowse, 2, 2);
        var options = new FlowLayoutPanel { Dock = DockStyle.Fill, WrapContents = false };
        options.Controls.Add(batch); options.Controls.Add(preload);
        layout.Controls.Add(options, 0, 6); layout.SetColumnSpan(options, 3);
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 37));
        var actions = new FlowLayoutPanel { Dock = DockStyle.Fill };
        var logs = new Button { Text = "Open logs", Height = 36, Width = 110 };
        logs.Click += delegate { Guard(delegate {
            string dir = Path.Combine(Home, "logs");
            Directory.CreateDirectory(dir);
            Process.Start(new ProcessStartInfo(dir) { UseShellExecute = true });
        }); };
        play.Click += delegate { Guard(StartGame); };
        actions.Controls.Add(play); actions.Controls.Add(logs);
        layout.Controls.Add(actions, 0, 7); layout.SetColumnSpan(actions, 3);
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 46));
        layout.Controls.Add(status, 0, 8); layout.SetColumnSpan(status, 3);
        game.Text = GuessGame(); sdk.Text = GuessSdk();
        profile.SelectedItem = FidelityPreset;
        status.Text = "F3 shows rendered frame times in the game.";
        if (File.Exists(Settings)) Guard(LoadSettings);
        timer.Tick += delegate { Guard(UpdateStatus); };
        timer.Start();
    }

    static void AddRow(TableLayoutPanel layout, int row, string label, Control control)
    {
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 37));
        layout.Controls.Add(new Label { Text = label, TextAlign = ContentAlignment.MiddleLeft, Dock = DockStyle.Fill }, 0, row);
        control.Dock = DockStyle.Fill;
        layout.Controls.Add(control, 1, row);
    }

    void Guard(Action action)
    {
        try { action(); } catch (Exception ex) { status.Text = ex.Message; }
    }

    void LoadSettings()
    {
        XElement e = XElement.Load(Settings);
        game.Text = (string)e.Element("game") ?? game.Text; sdk.Text = (string)e.Element("sdk") ?? sdk.Text;
        RestoreChoice(profile, (string)e.Element("profile")); RestoreChoice(cap, (string)e.Element("cap"));
        RestoreChoice(frames, (string)e.Element("frames")); batch.Checked = (bool?)e.Element("batch") ?? false;
    }

    static void RestoreChoice(ComboBox box, string value)
    {
        if (value != null && box.Items.Contains(value)) box.SelectedItem = value;
    }

    void SaveSettings()
    {
        Directory.CreateDirectory(Home);
        var data = new XElement("settings", new XElement("game", game.Text), new XElement("sdk", sdk.Text),
            new XElement("profile", profile.Text), new XElement("cap", cap.Text), new XElement("frames", frames.Text),
            new XElement("batch", batch.Checked));
        string tmp = Settings + ".new";
        data.Save(tmp);
        if (File.Exists(Settings)) File.Replace(tmp, Settings, null); else File.Move(tmp, Settings);
    }

    static bool OtherRuntime()
    {
        foreach (string name in new[] { "victory-pluh-runtime", "victory-pluh-runtime-fidelity", "whiplash-nvidia", "victory" })
        {
            var matches = Process.GetProcessesByName(name);
            foreach (var proc in matches) proc.Dispose();
            if (matches.Length != 0) return true;
        }
        return false;
    }

    void StartGame()
    {
        if (OtherRuntime()) { status.Text = "A VIctory or Whiplash runtime is already open. Close it before starting another run."; return; }
        string exe = Path.GetFullPath(game.Text.Trim().Trim('"'));
        if (!File.Exists(exe) || !String.Equals(Path.GetExtension(exe), ".exe", StringComparison.OrdinalIgnoreCase))
            throw new IOException("Choose the game executable first.");
        bool extreme = profile.SelectedIndex == 4;
        bool fidelityTuning = extreme || profile.Text == FidelityPreset;
        string runtime = Path.Combine(Root, "victory-pluh-runtime.exe");
        if (!File.Exists(runtime)) throw new IOException("Extract the launcher and runtime into the same folder.");
        string folder = sdk.Text.Trim().Trim('"');
        bool useDlss = folder.Length != 0;
        if (useDlss && !new[] { "sl.interposer.dll", "sl.common.dll", "sl.dlss.dll", "nvngx_dlss.dll" }.All(f => File.Exists(Path.Combine(folder, f))))
            throw new IOException("Select the x64 Streamline folder, or clear the field for the game's own upscaler.");
        if (frames.SelectedIndex > 0 && (!useDlss || !new[] { "sl.dlss_g.dll", "nvngx_dlssg.dll", "sl.reflex.dll", "sl.pcl.dll" }.All(f => File.Exists(Path.Combine(folder, f)))))
            throw new IOException("Frame generation needs the DLSS-G and Reflex files in the Streamline folder.");
        string mode = useDlss ? new[] { "performance", "balanced", "quality", "performance", "performance", "quality" }[profile.SelectedIndex] : "off";
        // The Extreme profile uses ordinary command lists to keep character and wall materials
        // intact in the prison sequence. Async submission keeps DLSS Frame Generation active.
        string args = "play \"" + exe + "\" --rtx5080 --ignore-saved-settings --fg-type dlss --dlss " + mode
            + " --set VICTORY_SHUTDOWN_SECONDS=600"
            + (profile.SelectedIndex == 2 ? "" : " --series-s") + " --fps " + (cap.SelectedIndex == 0 ? "1000" : cap.Text)
            + (frames.SelectedIndex == 0 ? "" : " --framegen " + (frames.SelectedIndex == 1 ? "2" : "3"))
            + " --set VICTORY_RELAY_COPY=" + (fidelityTuning ? "1" : "0")
            + " --set VICTORY_STREAMLINE_PRESENT=1 --set VICTORY_BUILD_NAME=VIctory-Pluh --set VICTORY_PLUH_WATER_LAYOUT=1 --set VICTORY_PLUH_READBACK=" + (batch.Checked ? "1" : "0")
            + (profile.SelectedIndex == 3 ? " --set VICTORY_WINDOWS_BAR_MB=768 --set VICTORY_FRONT_FAST=1" : "")
            + (extreme ? " --set VICTORY_PLUH_TERRAIN_VIEWS=1 --set VICTORY_THIN=0 --set VICTORY_ASYNC_SUBMIT=1" : "")
            + (fidelityTuning ? String.Concat(FidelitySwitches.Select(value => " --set VICTORY_" + value)) : "")
            + (preload.Checked ? " --preload" : "");
        SaveSettings();
        var start = new ProcessStartInfo(runtime, args) { WorkingDirectory = Root, UseShellExecute = false, CreateNoWindow = !preload.Checked };
        // Keep the user's established cache and save roots, and isolate this fork's logs, warm-up marker and menu.
        string old = Environment.GetEnvironmentVariable("WHIPLASH_HOME") ?? Environment.GetEnvironmentVariable("VICTORY_HOME") ?? Path.Combine(Local, "victory");
        foreach (string key in new[] { "WHIPLASH_HOME", "WHIPLASH_GAME_DIR", "WHIPLASH_STREAMLINE_DIR" })
            start.EnvironmentVariables.Remove(key);
        start.EnvironmentVariables["VICTORY_HOME"] = Home;
        start.EnvironmentVariables["VICTORY_GAME_DIR"] = Path.GetDirectoryName(exe);
        foreach (string kind in new[] { "CACHE", "DATA" })
        {
            string key = "VICTORY_" + kind + "_DIR";
            if (String.IsNullOrWhiteSpace(start.EnvironmentVariables[key]))
                start.EnvironmentVariables[key] = Path.Combine(old, kind.ToLowerInvariant());
        }
        if (useDlss) start.EnvironmentVariables["VICTORY_STREAMLINE_DIR"] = folder;
        child = Process.Start(start);
        play.Enabled = false;
        status.Text = preload.Checked ? "Preparing shaders. The console shows progress." : "Starting the runtime...";
        preload.Checked = false;
    }

    void UpdateStatus()
    {
        if (child == null) return;
        child.Refresh();
        if (child.HasExited)
        {
            uint code = unchecked((uint)child.ExitCode);
            status.Text = code == 0x887A0005 || code == 0x887A0006
                ? "GPU device lost. Open logs for the last command and driver report."
                : "Runtime exited (0x" + code.ToString("X8") + "). Open logs for this session.";
            child.Dispose(); child = null; play.Enabled = true;
        }
        else if (!String.IsNullOrEmpty(child.MainWindowTitle))
            status.Text = child.MainWindowTitle;
    }

    [STAThread]
    static void Main()
    {
        bool first;
        using (var single = new Mutex(true, @"Local\VIctory-Pluh-Launcher", out first))
        {
            if (!first) { MessageBox.Show("VIctory-Pluh Launcher is already open."); return; }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new Launcher());
        }
    }
}
