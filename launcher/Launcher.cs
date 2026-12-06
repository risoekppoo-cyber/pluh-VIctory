using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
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
    const string ConsoleProfile = "VICTORY_MENU_CONSOLE";
    const string SeriesXResolution = "VICTORY_MENU_RES";
    const string SeriesSResolution = "VICTORY_MENU_S_RES";
    const string Dlss = "VICTORY_MENU_DLSS";
    const string FrameGeneration = "VICTORY_MENU_FRAMEGEN";
    const string FrameGenerationType = "VICTORY_MENU_FG_TYPE";
    const string Fps = "VICTORY_MENU_FPS";
    const string Bounce = "VICTORY_RT_RESOLVE";
    const string PresetDefault = "Use preset / runtime default";

    enum MenuGroup { Graphics, FrameRate, Lighting, Overlay, Input, Advanced, Submission }

    sealed class MenuItem
    {
        public readonly MenuGroup Group;
        public readonly string Key, Label, Help;
        public readonly string[] Values, Labels;

        public MenuItem(MenuGroup group, string key, string label, string help, params string[] choices)
        {
            Group = group;
            Key = key;
            Label = label;
            Help = help;
            Values = new string[choices.Length / 2];
            Labels = new string[Values.Length];
            for (int i = 0; i < Values.Length; i++)
            {
                Values[i] = choices[2 * i];
                Labels[i] = choices[2 * i + 1];
            }
        }
    }

    // Keep labels, values, and help in sync with victory-gpu/src/host/menu.rs (ITEMS).
    static readonly MenuItem[] MenuItems = {
        new MenuItem(MenuGroup.Graphics, "VICTORY_MENU_DLSS", "DLSS Super Resolution",
            "NVIDIA DLSS upscaling: renders below the output resolution and reconstructs it." + "\n" +
            "DLAA renders at native resolution with DLSS anti-aliasing. Needs an RTX card and NVIDIA's files.",
            "quality", "Quality", "balanced", "Balanced", "performance", "Performance", "dlaa", "DLAA (native)", "off", "Off"),
        new MenuItem(MenuGroup.Graphics, "VICTORY_DLSS_PRESET", "DLSS model preset",
            "Which DLSS model preset is used. Default lets the installed DLSS version choose.",
            "", "Chosen by DLSS", "k", "K", "j", "J", "m", "M", "l", "L"),
        new MenuItem(MenuGroup.Graphics, "VICTORY_MENU_RES", "Resolution",
            "3840 x 2160 is the console's own; 2560 x 1440 is native 1440p;" + "\n" +
            "1080p upscaled uses the game's own upscaler.",
            "1440", "2560 x 1440", "1080to1440", "1920 x 1080 upscaled to 1440p", "4k", "3840 x 2160"),
        new MenuItem(MenuGroup.Graphics, "VICTORY_MENU_S_RES", "Render resolution",
            "The resolution the game renders at on Series S; the output is 1920 x 1080." + "\n" +
            "Other than 720 needs DLSS, and sets its mode: 1080 DLAA, 720 Quality, 626 Balanced, 540 Performance.",
            "1080", "1920 x 1080 (DLAA)", "720", "1280 x 720 (console default)", "626", "1113 x 626", "540", "960 x 540 (fastest)"),
        new MenuItem(MenuGroup.Graphics, "VICTORY_MENU_CONSOLE", "Console profile",
            "Which console the game runs as. It sets the game's own detail and resolution targets.",
            "series-x", "Series X (full detail)", "series-s", "Series S (lower detail, faster)"),
        new MenuItem(MenuGroup.Graphics, "VICTORY_FULLSCREEN", "Borderless fullscreen",
            "A borderless window that covers the display.",
            "", "Off", "1", "On"),
        new MenuItem(MenuGroup.FrameRate, "VICTORY_MENU_FRAMEGEN", "Frame generation",
            "Inserts generated frames between rendered ones: 2x doubles the displayed frame rate, up to 6x." + "\n" +
            "The game still simulates at the rendered rate, and input latency rises. Above 2x needs multi frame generation.",
            "0", "Off", "2", "2x", "3", "3x", "4", "4x", "5", "5x", "6", "6x"),
        new MenuItem(MenuGroup.FrameRate, "VICTORY_MENU_FG_TYPE", "Frame generation type",
            "DLSS Frame Generation (RTX 40 and 50) or AMD FSR 3 frame generation (other cards). Auto uses DLSS where it runs.",
            "auto", "Auto", "dlss", "DLSS", "fsr", "FSR 3"),
        new MenuItem(MenuGroup.FrameRate, "VICTORY_MFG_UNLOCKER", "MFG unlocker mod (not in this build)",
            "A third-party mod that enables DLSS frame generation on RTX 20 and 30. It is not in this build:" + "\n" +
            "turned on, the game starts without it.",
            "", "Off", "1", "On"),
        new MenuItem(MenuGroup.FrameRate, "VICTORY_MENU_FPS", "FPS limit",
            "Caps the rendered frame rate. 30 is the console's own cap.",
            "1000", "Unlimited", "120", "120", "60", "60", "30", "30 (console default)"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_RT_RESOLVE", "Real bounce light (best picture, slower)",
            "The game's own bounced light: lit walls and floors in shade. Costs about a quarter of the frame rate today.",
            "", "Off", "1", "On"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_AMBIENT", "Ambient light fallback",
            "An approximate ambient term. The number is its intensity.",
            "0.8", "On (0.8)", "1", "Brighter (1.0)", "0.5", "Dimmer (0.5)", "", "Off"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_AMBIENT_SPECULAR", "Reflection fallback",
            "Approximate specular reflections.",
            "1", "On", "", "Off"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_AMBIENT_AIR", "Fog brightness clamp",
            "Clamps how bright volumetric fog gets with the ambient fallback.",
            "1.5", "1.5", "1", "1", "2", "2", "", "None"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_BVH_BUILDER", "Ray tracing: full BVH (experimental)",
            "Builds the game's full ray-tracing acceleration structure (BVH). A few frames a second for now.",
            "", "Off", "1", "On"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_WATER_LIGHT", "Water lighting",
            "The water's own tiled lighting passes, on 32-lane GPUs too. Off leaves them out.",
            "", "On", "0", "Off"),
        new MenuItem(MenuGroup.Lighting, "VICTORY_LEAVE_OUT", "Heat haze and decal defrag",
            "Two effects that are expensive for now.",
            "02384a60fda6f2d0,731a39171b568298", "Skip (faster)", "", "Run (slower)"),
        new MenuItem(MenuGroup.Overlay, "VICTORY_FPS_LINE", "FPS counter",
            "The FPS counter in the top-left corner.",
            "1", "On", "0", "Off"),
        new MenuItem(MenuGroup.Overlay, "VICTORY_PANEL", "Performance overlay (F3)",
            "Frame time, CPU and GPU timings and draw calls, for troubleshooting.",
            "0", "Off", "1", "On"),
        new MenuItem(MenuGroup.Input, "VICTORY_MOUSE_CAPTURE", "Lock cursor to window",
            "Confines the mouse cursor to the game window.",
            "", "Off", "1", "On"),
        new MenuItem(MenuGroup.Input, "VICTORY_IME_ENGLISH", "Force English keyboard layout",
            "Types with the English layout whatever the Windows input language is.",
            "", "Off", "1", "On"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_EARLY_DEPTH", "Early depth test (early-Z)",
            "Lets the GPU reject hidden pixels before shading them. Faster.",
            "1", "On", "", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_WC_NO_BACK", "Skip large GPU readbacks",
            "Keeps large buffers on the GPU instead of copying them back to system memory. Faster.",
            "1", "On", "", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_SOFT_VIEWS", "Soft views (no hitch at cuts)",
            "Avoids a short hitch when a cutscene changes scene.",
            "copies", "On", "", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_TEXTURE_NO_WAIT", "Async texture uploads",
            "The game carries on while a texture uploads; it may pop in a moment late.",
            "1", "On", "", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_RELAY", "Command relay",
            "How draw commands are handed to the GPU. 2 is fastest." + "\n" +
            "Off turns frame generation off: it needs the relay.",
            "2", "2", "1", "1", "0", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_CARD_STEPS", "GPU-side copies",
            "Moves small memory copies from the CPU to the GPU. 2 is fastest.",
            "2", "2", "1", "1", "0", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_INDIRECT_BATCH", "Draw call batching",
            "Sends small pieces of drawing together. 2 is fastest.",
            "2", "2", "1", "1", "0", "Off"),
        new MenuItem(MenuGroup.Advanced, "VICTORY_CARD_BUFFERS_MIN_KB", "Compare on the card from",
            "Blocks this size or larger are compared on the card.",
            "64", "64 KB", "1024", "1024 KB"),
        new MenuItem(MenuGroup.Submission, "VICTORY_THIN", "Thin command lists",
            "The game's command-list calls only write down their arguments; VIctory's threads translate them." + "\n" +
            "If characters' heads are missing, turn it off, with async submission on: both off turns frame generation off.",
            "1", "On", "", "Off"),
        new MenuItem(MenuGroup.Submission, "VICTORY_JOIN_PARTS", "Join submission parts",
            "Prepares up to this many parts of the game's submissions together. 1 prepares each on its own.",
            "8", "8", "", "1 (Off)"),
        new MenuItem(MenuGroup.Submission, "VICTORY_ASYNC_SUBMIT", "Async submission",
            "Submissions are prepared on a thread of VIctory's own. Thin command lists turn it on themselves;" + "\n" +
            "with them off, frame generation needs it: turning both off turns frame generation off.",
            "", "Off", "1", "On"),
    };

    static readonly string[] SeriesSDlssModes = { "dlaa", "quality", "balanced", "performance" };
    static readonly string[] PresetDlssModes = { "performance", "balanced", "quality", "performance", "performance", "quality" };
    static readonly string LogsDirectory = Path.Combine(Home, "logs");

    readonly TextBox game = new TextBox(), sdk = new TextBox();
    readonly ComboBox profile = Choice("Performance   /   1080p", "Balanced   /   1080p", "Quality   /   4K", "RTX 5080   /   1080p", "RTX 5080 Extreme   /   1080p (experimental)", FidelityPreset);
    readonly CheckBox batch = Check("Batch GPU readbacks (experimental)");
    readonly CheckBox preload = Check("Preload shaders before play");
    readonly CheckBox kbm = Check("PC keyboard && mouse controls");
    readonly CheckBox autoLook = Check("Auto mouse look (no F2 needed)");
    readonly CheckBox wheel = Check("Mouse wheel switches weapons");
    readonly CheckBox invertY = Check("Invert mouse Y");
    readonly CheckBox mods = Check("Enable mod menu (F1 \u2192 Mods)");
    readonly NumericUpDown sensitivity = new NumericUpDown { Minimum = 0.1m, Maximum = 5m, Value = 1m, DecimalPlaces = 1, Increment = 0.1m, Width = 95 };
    readonly TextBox extra = new TextBox { Multiline = true, ScrollBars = ScrollBars.Vertical, Height = 130, AcceptsReturn = true };
    readonly Dictionary<string, ComboBox> menuChoices = new Dictionary<string, ComboBox>();
    readonly ToolTip tips = new ToolTip { AutoPopDelay = 12000 };
    readonly Label status = new Label { AutoEllipsis = true, Dock = DockStyle.Fill, Padding = new Padding(12, 0, 12, 0), TextAlign = ContentAlignment.MiddleLeft };
    readonly Label resolutionNotice = new Label { AutoSize = true, Text = "This runtime supports 4K output on Series X." };
    readonly Button play = new Button { Text = "&Play", AutoSize = true };
    readonly Button stop = new Button { Text = "Stop game", AutoSize = true, Enabled = false };
    readonly Button stopFromLogs = new Button { Text = "Stop game", AutoSize = true, Enabled = false };
    readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 1000 };
    Process child;
    bool stopping;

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
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        Font = new Font("Segoe UI", 10);
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(820, 565);
        MinimumSize = new Size(640, 430);

        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 2 };
        layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 36));
        var tabs = new TabControl { Dock = DockStyle.Fill, Margin = new Padding(10, 10, 10, 0) };
        layout.Controls.Add(tabs, 0, 0);
        layout.Controls.Add(status, 0, 1);
        Controls.Add(layout);

        BuildPlayTab(AddTab(tabs, "Play"));
        var graphics = AddTab(tabs, "Graphics & Lighting");
        AddMenuGroup(graphics, "Graphics", MenuGroup.Graphics);
        AddMenuGroup(graphics, "Frame rate", MenuGroup.FrameRate);
        AddMenuGroup(graphics, "Lighting and water", MenuGroup.Lighting);
        BuildControlsTab(AddTab(tabs, "Controls"));
        AddMenuGroup(AddTab(tabs, "Overlay"), null, MenuGroup.Overlay);
        BuildModsTab(AddTab(tabs, "Mods"));
        BuildAdvancedTab(AddTab(tabs, "Advanced"));
        AddWide(AddTab(tabs, "Logs"), Buttons(
            ActionButton("Open logs folder", OpenLogs), ActionButton("Open latest log", OpenLatestLog), stopFromLogs));

        game.Text = GuessGame();
        sdk.Text = GuessSdk();
        profile.SelectedItem = FidelityPreset;
        status.Text = "F3 shows rendered frame times in the game.";
        if (File.Exists(Settings)) Guard(LoadSettings);

        profile.SelectedIndexChanged += delegate { UpdateResolutionControls(); };
        menuChoices[ConsoleProfile].SelectedIndexChanged += delegate { UpdateResolutionControls(); };
        menuChoices[SeriesXResolution].SelectedIndexChanged += delegate { UpdateResolutionControls(); };
        // On Series S, the render size and DLSS mode describe the same setting.
        menuChoices[Dlss].SelectionChangeCommitted += delegate {
            if (IsSeriesS()) SelectValue(SeriesSResolution, null);
        };
        menuChoices[SeriesSResolution].SelectionChangeCommitted += delegate {
            if (MenuValue(SeriesSResolution) != null) SelectValue(Dlss, null);
        };
        UpdateResolutionControls();

        play.Click += delegate { Guard(StartGame); };
        stop.Click += delegate { Guard(StopGame); };
        stopFromLogs.Click += delegate { Guard(StopGame); };
        timer.Tick += delegate { Guard(UpdateStatus); };
        timer.Start();
        FormClosing += delegate { Guard(delegate { SaveSettings(preload.Checked); }); };
        FormClosed += delegate {
            timer.Dispose();
            tips.Dispose();
            if (child != null) child.Dispose();
        };
    }

    protected override void OnLoad(EventArgs e)
    {
        base.OnLoad(e);
        Rectangle area = Screen.FromControl(this).WorkingArea;
        Size = new Size(Math.Min(Width, area.Width), Math.Min(Height, area.Height));
    }

    static CheckBox Check(string text)
    {
        return new CheckBox { Text = text, AutoSize = true };
    }

    Button ActionButton(string text, Action action)
    {
        var button = new Button { Text = text, AutoSize = true };
        button.Click += delegate { Guard(action); };
        return button;
    }

    static FlowLayoutPanel Buttons(params Button[] buttons)
    {
        var row = new FlowLayoutPanel { AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top };
        row.Controls.AddRange(buttons);
        return row;
    }

    static TableLayoutPanel AddTab(TabControl tabs, string name)
    {
        var page = new TabPage(name) { UseVisualStyleBackColor = true };
        var scroll = new Panel { Dock = DockStyle.Fill, AutoScroll = true };
        var table = new TableLayoutPanel {
            Dock = DockStyle.Top, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 3, Padding = new Padding(12)
        };
        table.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        table.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        table.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        scroll.Controls.Add(table);
        page.Controls.Add(scroll);
        tabs.TabPages.Add(page);
        return table;
    }

    static Label AddRow(TableLayoutPanel table, string text, Control field, Button browse = null)
    {
        int row = table.RowCount++;
        table.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        var label = new Label { Text = text, AutoSize = true, Anchor = AnchorStyles.Left, Margin = new Padding(3, 6, 12, 6) };
        table.Controls.Add(label, 0, row);
        field.Anchor = AnchorStyles.Left | AnchorStyles.Right;
        table.Controls.Add(field, 1, row);
        if (browse == null) table.SetColumnSpan(field, 2);
        else table.Controls.Add(browse, 2, row);
        return label;
    }

    static void AddWide(TableLayoutPanel table, Control control)
    {
        int row = table.RowCount++;
        table.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        table.Controls.Add(control, 0, row);
        table.SetColumnSpan(control, 3);
    }

    void BuildPlayTab(TableLayoutPanel table)
    {
        AddRow(table, "Game executable", game, ActionButton("Browse...", delegate {
            using (var dialog = new OpenFileDialog { Filter = "Game executable (*.exe)|*.exe", CheckFileExists = true })
                if (dialog.ShowDialog(this) == DialogResult.OK) game.Text = dialog.FileName;
        }));
        AddRow(table, "Streamline folder", sdk, ActionButton("Browse...", delegate {
            using (var dialog = new FolderBrowserDialog { Description = "Select the folder containing sl.interposer.dll", SelectedPath = sdk.Text })
                if (dialog.ShowDialog(this) == DialogResult.OK) sdk.Text = dialog.SelectedPath;
        }));
        AddRow(table, "Graphics preset", profile);
        foreach (string key in new[] { ConsoleProfile, SeriesXResolution, SeriesSResolution, Dlss, Fps, FrameGeneration })
            AddMenuItem(table, MenuItems.Single(item => item.Key == key));
        AddWide(table, resolutionNotice);
        AddWide(table, preload);
        AddWide(table, Buttons(play, stop, ActionButton("Open logs", OpenLogs)));
    }

    void BuildControlsTab(TableLayoutPanel table)
    {
        AddWide(table, kbm);
        AddWide(table, autoLook);
        AddWide(table, wheel);
        AddWide(table, invertY);
        AddRow(table, "Mouse sensitivity", sensitivity);
        sensitivity.Anchor = AnchorStyles.Left;
        AddMenuGroup(table, null, MenuGroup.Input);
        AddHeading(table, "PC key bindings");
        AddWide(table, new TextBox {
            Dock = DockStyle.Top, Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical,
            Height = 235, Text = String.Join(Environment.NewLine, new[] {
                "W / A / S / D: Move (left stick)", "Mouse: Camera", "I / J / K / L: Camera fallback (right stick)",
                "LMB: Attack (RT)", "RMB: Aim (LT)", "MMB: Look behind", "Wheel: Next / previous weapon",
                "F2 or backtick: Toggle mouse look", "F1: Settings menu",
                "Esc: Pause / Map, also unlocks mouse look", "P: Pause / Map", "V: Change camera perspective",
                "Left Shift / Right Shift: Sprint", "Enter: Confirm (menus)", "Space: Jump / Climb / Vault",
                "X: Jump / Climb / Vault fallback", "R: Reload / Melee", "Backspace: Back / Cancel (menus)",
                "F: Enter / Exit vehicle", "Tab: Weapon wheel (LB)", "Q: Take cover / Handbrake (RB)",
                "Left Ctrl / Right Ctrl: Crouch / Stealth / Horn (L3)", "C: Look behind / Special (R3)",
                "Caps Lock: Special (R3)", "H: Special fallback (R3)", "E: Interact / Talk (D-pad Right)",
                "Right arrow: D-pad Right", "Up arrow: Phone (D-pad Up)", "M: Phone / Menu (D-pad Up)",
                "Down arrow: Character wheel / Minimap (D-pad Down)", "Z: Expand minimap / Character wheel (D-pad Down)",
                "Left arrow: D-pad Left", "G: Throw / Context left (D-pad Left)"
            })
        });
    }

    void BuildModsTab(TableLayoutPanel table)
    {
        AddWide(table, mods);
        AddWide(table, new Label { AutoSize = true, Text =
            "In the game, open F1 \u2192 Mods \u2192 Draw picker.\n" +
            "Left / Right picks a draw. Enter hides or unhides it. Esc clears the selection." });
        AddWide(table, Buttons(ActionButton("Open mods folder", OpenMods)));
    }

    void BuildAdvancedTab(TableLayoutPanel table)
    {
        AddWide(table, batch);
        AddMenuGroup(table, null, MenuGroup.Advanced);
        AddMenuGroup(table, "Command submission", MenuGroup.Submission);
        AddHeading(table, "Extra settings");
        AddWide(table, new Label { AutoSize = true, Text = "Enter one VICTORY_NAME=value per line. These settings apply last." });
        extra.Dock = DockStyle.Top;
        AddWide(table, extra);
    }

    void AddHeading(TableLayoutPanel table, string title)
    {
        AddWide(table, new Label { Text = title, AutoSize = true, Font = new Font(Font, FontStyle.Bold), Margin = new Padding(3, 12, 3, 4) });
    }

    void AddMenuGroup(TableLayoutPanel table, string title, MenuGroup group)
    {
        if (title != null) AddHeading(table, title);
        foreach (var item in MenuItems.Where(item => item.Group == group && !menuChoices.ContainsKey(item.Key)))
            AddMenuItem(table, item);
    }

    void AddMenuItem(TableLayoutPanel table, MenuItem item)
    {
        var box = Choice(new[] { PresetDefault }.Concat(item.Labels).ToArray());
        menuChoices.Add(item.Key, box);
        Label label = AddRow(table, item.Label.Replace("&", "&&"), box);
        tips.SetToolTip(label, item.Help);
        tips.SetToolTip(box, item.Help);
    }

    string MenuValue(string key)
    {
        int index = menuChoices[key].SelectedIndex;
        return index <= 0 ? null : MenuItems.Single(item => item.Key == key).Values[index - 1];
    }

    void SelectValue(string key, string value)
    {
        var item = MenuItems.Single(row => row.Key == key);
        menuChoices[key].SelectedIndex = Array.IndexOf(item.Values, value) + 1;
    }

    bool IsSeriesS()
    {
        return (MenuValue(ConsoleProfile) ?? (profile.SelectedIndex == 2 ? "series-x" : "series-s")) == "series-s";
    }

    void UpdateResolutionControls()
    {
        bool seriesS = IsSeriesS();
        menuChoices[SeriesXResolution].Enabled = !seriesS;
        menuChoices[SeriesSResolution].Enabled = seriesS;
        string resolution = MenuValue(SeriesXResolution);
        resolutionNotice.Visible = !seriesS && resolution != null && resolution != "4k";
    }

    static void OpenPath(string path)
    {
        using (var process = Process.Start(new ProcessStartInfo(path) { UseShellExecute = true })) { }
    }

    static void OpenLogs()
    {
        Directory.CreateDirectory(LogsDirectory);
        OpenPath(LogsDirectory);
    }

    static void OpenLatestLog()
    {
        var latest = Directory.Exists(LogsDirectory)
            ? new DirectoryInfo(LogsDirectory).EnumerateFiles("*.log").OrderByDescending(log => log.LastWriteTimeUtc).FirstOrDefault()
            : null;
        if (latest == null) throw new IOException("There are no runtime logs yet.");
        OpenPath(latest.FullName);
    }

    void OpenMods()
    {
        // The runtime sets VICTORY_MENU_FILE under the launcher's VICTORY_HOME.
        var customFile = ExtraSettings().LastOrDefault(pair => pair.Key == "VICTORY_MODS_FILE").Value;
        string folder = String.IsNullOrEmpty(customFile) ? Home : Path.GetDirectoryName(Path.GetFullPath(Path.Combine(Root, customFile)));
        Directory.CreateDirectory(folder);
        OpenPath(folder);
    }

    void Guard(Action action)
    {
        try { action(); } catch (Exception ex) { status.Text = ex.Message; }
    }

    void LoadSettings()
    {
        XElement e = XElement.Load(Settings);
        game.Text = (string)e.Element("game") ?? game.Text;
        sdk.Text = (string)e.Element("sdk") ?? sdk.Text;
        string savedProfile = (string)e.Element("profile");
        if (savedProfile != null && profile.Items.Contains(savedProfile)) profile.SelectedItem = savedProfile;
        batch.Checked = ReadCheck(e, "batch");
        preload.Checked = ReadCheck(e, "preload");
        kbm.Checked = ReadCheck(e, "kbm");
        autoLook.Checked = ReadCheck(e, "autoLook");
        wheel.Checked = ReadCheck(e, "wheel");
        invertY.Checked = ReadCheck(e, "invertY");
        mods.Checked = ReadCheck(e, "mods");
        extra.Text = (string)e.Element("extra") ?? "";
        decimal savedSensitivity;
        if (Decimal.TryParse((string)e.Element("sensitivity"), NumberStyles.Number, CultureInfo.InvariantCulture, out savedSensitivity)
            && savedSensitivity >= sensitivity.Minimum && savedSensitivity <= sensitivity.Maximum)
            sensitivity.Value = savedSensitivity;

        XElement overrides = e.Element("overrides");
        if (overrides == null)
        {
            string oldCap = (string)e.Element("cap");
            if (oldCap == "60" || oldCap == "30") SelectValue(Fps, oldCap);
            string oldFrames = (string)e.Element("frames");
            if (oldFrames == "2x" || oldFrames == "3x") SelectValue(FrameGeneration, oldFrames.Substring(0, 1));
            return;
        }
        foreach (var entry in overrides.Elements("setting"))
        {
            string key = (string)entry.Attribute("name");
            if (key != null && menuChoices.ContainsKey(key)) SelectValue(key, entry.Value);
        }
    }

    static bool ReadCheck(XElement settings, string key)
    {
        bool value;
        return Boolean.TryParse((string)settings.Element(key), out value) && value;
    }

    void SaveSettings(bool preloadNextLaunch)
    {
        Directory.CreateDirectory(Home);
        var overrides = new XElement("overrides");
        foreach (var item in MenuItems)
        {
            string value = MenuValue(item.Key);
            if (value != null) overrides.Add(new XElement("setting", new XAttribute("name", item.Key), value));
        }
        string fps = MenuValue(Fps) ?? "1000";
        string frames = MenuValue(FrameGeneration) ?? "0";
        var data = new XElement("settings", new XElement("game", game.Text), new XElement("sdk", sdk.Text),
            new XElement("profile", profile.Text), new XElement("cap", fps == "1000" ? "Uncapped" : fps),
            new XElement("frames", frames == "0" ? "Off" : frames + "x"),
            new XElement("batch", batch.Checked), new XElement("preload", preloadNextLaunch),
            new XElement("kbm", kbm.Checked), new XElement("autoLook", autoLook.Checked),
            new XElement("wheel", wheel.Checked), new XElement("invertY", invertY.Checked),
            new XElement("mods", mods.Checked), new XElement("sensitivity", sensitivity.Value),
            new XElement("extra", extra.Text), overrides);
        string tmp = Settings + ".new";
        data.Save(tmp);
        if (File.Exists(Settings)) File.Replace(tmp, Settings, null); else File.Move(tmp, Settings);
    }

    IEnumerable<KeyValuePair<string, string>> ExtraSettings()
    {
        var lines = extra.Lines;
        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i].Trim();
            if (line.Length == 0) continue;
            int equals = line.IndexOf('=');
            string name = equals < 0 ? "" : line.Substring(0, equals).Trim();
            if (!Regex.IsMatch(name, @"^VICTORY_[A-Za-z0-9_]+$") || line.IndexOf('\0') >= 0)
                throw new FormatException("Extra settings line " + (i + 1) + " must be VICTORY_NAME=value.");
            yield return new KeyValuePair<string, string>(name, line.Substring(equals + 1).Trim());
        }
    }

    static string QuoteArgument(string value)
    {
        if (value.Length != 0 && value.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) return value;
        // Windows doubles backslashes before a quote and before the closing quote.
        string escaped = Regex.Replace(value, @"(\\*)" + '"', "$1$1\\" + '"');
        escaped = Regex.Replace(escaped, @"(\\+)$", "$1$1");
        return '"' + escaped + '"';
    }

    static void AddSwitch(StringBuilder args, string key, string value)
    {
        args.Append(" --set ").Append(QuoteArgument(key + "=" + value));
    }

    void AddOverrides(StringBuilder args)
    {
        string bounce = MenuValue(Bounce);
        if (bounce != null)
        {
            // The F1 bounce-light choice also sets the three fallback values.
            AddSwitch(args, "VICTORY_AMBIENT", bounce == "1" ? "" : "0.8");
            AddSwitch(args, "VICTORY_AMBIENT_AIR", bounce == "1" ? "" : "1.5");
            AddSwitch(args, "VICTORY_AMBIENT_SPECULAR", bounce == "1" ? "" : "1");
        }
        foreach (var item in MenuItems.Where(item => !item.Key.StartsWith("VICTORY_MENU_", StringComparison.Ordinal)))
        {
            string value = MenuValue(item.Key);
            if (value != null) AddSwitch(args, item.Key, value);
        }
        if (kbm.Checked) AddSwitch(args, "VICTORY_KBM_PC", "1");
        if (autoLook.Checked) AddSwitch(args, "VICTORY_KBM_AUTO_LOOK", "1");
        if (wheel.Checked) AddSwitch(args, "VICTORY_KBM_WHEEL", "1");
        if (sensitivity.Value != 1m) AddSwitch(args, "VICTORY_MOUSE_SENS", sensitivity.Value.ToString(CultureInfo.InvariantCulture));
        if (invertY.Checked) AddSwitch(args, "VICTORY_MOUSE_INVERT_Y", "1");
        if (mods.Checked) AddSwitch(args, "VICTORY_MODS", "1");
        foreach (var entry in ExtraSettings()) AddSwitch(args, entry.Key, entry.Value);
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
        string runtime = Path.Combine(Root, "victory-pluh-runtime.exe");
        if (!File.Exists(runtime)) throw new IOException("Extract the launcher and runtime into the same folder.");
        string folder = sdk.Text.Trim().Trim('"');
        bool useDlss = folder.Length != 0;
        if (useDlss && !new[] { "sl.interposer.dll", "sl.common.dll", "sl.dlss.dll", "nvngx_dlss.dll" }.All(f => File.Exists(Path.Combine(folder, f))))
            throw new IOException("Select the x64 Streamline folder, or clear the field for the game's own upscaler.");
        var start = new ProcessStartInfo(runtime, LaunchArguments(exe, folder)) {
            WorkingDirectory = Root, UseShellExecute = false, CreateNoWindow = !preload.Checked
        };
        SaveSettings(false);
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
        stopping = false;
        SetRunning(true);
        status.Text = preload.Checked ? "Preparing shaders. The console shows progress." : "Starting the runtime...";
        preload.Checked = false;
    }

    string LaunchArguments(string exe, string folder)
    {
        bool extreme = profile.SelectedIndex == 4;
        bool fidelityTuning = extreme || profile.Text == FidelityPreset;
        bool seriesS = IsSeriesS();
        string resolution = MenuValue(SeriesXResolution);
        if (!seriesS && resolution != null && resolution != "4k")
            throw new IOException("Select 3840 x 2160 or use the preset. This runtime supports 4K output on Series X.");

        string renderSize = seriesS ? MenuValue(SeriesSResolution) : null;
        string mode = MenuValue(Dlss);
        if (renderSize != null)
        {
            if (folder.Length != 0 || renderSize != "720")
            {
                int index = Array.IndexOf(MenuItems.Single(item => item.Key == SeriesSResolution).Values, renderSize);
                mode = SeriesSDlssModes[index];
            }
            else mode = "off";
        }
        mode = mode ?? (folder.Length != 0 ? PresetDlssModes[profile.SelectedIndex] : "off");
        string frames = MenuValue(FrameGeneration) ?? "0";
        string fgType = MenuValue(FrameGenerationType) ?? "dlss";
        if (frames != "0" && (folder.Length == 0 || mode == "off"))
            throw new IOException("Frame generation needs DLSS and the x64 Streamline folder.");
        if (frames != "0" && fgType == "dlss"
            && !new[] { "sl.dlss_g.dll", "nvngx_dlssg.dll", "sl.reflex.dll", "sl.pcl.dll" }.All(f => File.Exists(Path.Combine(folder, f))))
            throw new IOException("Frame generation needs the DLSS-G and Reflex files in the Streamline folder.");
        if (mode != "off" && folder.Length == 0)
            throw new IOException("Select the x64 Streamline folder to use DLSS.");

        // The runtime translates its VICTORY_MENU_* choices from these flags.
        // The Extreme profile uses ordinary command lists to keep character and wall materials
        // intact in the prison sequence. Async submission keeps DLSS Frame Generation active.
        var args = new StringBuilder("play \"" + exe + "\" --rtx5080 --ignore-saved-settings --fg-type " + fgType + " --dlss " + mode
            + " --set VICTORY_SHUTDOWN_SECONDS=600"
            + (seriesS ? " --series-s" : "") + " --fps " + (MenuValue(Fps) ?? "1000")
            + (!seriesS && resolution != null ? " --res " + resolution : "")
            + (frames == "0" ? "" : " --framegen " + frames)
            + " --set VICTORY_RELAY_COPY=" + (fidelityTuning ? "1" : "0")
            + " --set VICTORY_STREAMLINE_PRESENT=1 --set VICTORY_BUILD_NAME=VIctory-Pluh --set VICTORY_PLUH_WATER_LAYOUT=1 --set VICTORY_PLUH_READBACK=" + (batch.Checked ? "1" : "0")
            + (profile.SelectedIndex == 3 ? " --set VICTORY_WINDOWS_BAR_MB=768 --set VICTORY_FRONT_FAST=1" : "")
            + (extreme ? " --set VICTORY_PLUH_TERRAIN_VIEWS=1 --set VICTORY_THIN=0 --set VICTORY_ASYNC_SUBMIT=1" : "")
            + (fidelityTuning ? String.Concat(FidelitySwitches.Select(value => " --set VICTORY_" + value)) : "")
            + (preload.Checked ? " --preload" : ""));
        AddOverrides(args);
        return args.ToString();
    }

    void SetRunning(bool running)
    {
        play.Enabled = !running;
        stop.Enabled = stopFromLogs.Enabled = running && !stopping;
    }

    void StopGame()
    {
        if (child == null) return;
        if (!child.HasExited)
        {
            try { child.Kill(); }
            catch (InvalidOperationException) { if (!child.HasExited) throw; }
            stopping = true;
            SetRunning(true);
            status.Text = "Stopping the runtime...";
        }
        UpdateStatus();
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
            if (stopping) status.Text = "Runtime stopped.";
            child.Dispose();
            child = null;
            SetRunning(false);
        }
        else if (!stopping && !String.IsNullOrEmpty(child.MainWindowTitle))
            status.Text = child.MainWindowTitle;
    }

    [DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    [STAThread]
    static void Main()
    {
        bool first;
        using (var single = new Mutex(true, @"Local\VIctory-Pluh-Launcher", out first))
        {
            if (!first) { MessageBox.Show("VIctory-Pluh Launcher is already open."); return; }
            SetProcessDPIAware();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new Launcher());
        }
    }
}
