function h = createGUI()
% CREATEGUI 构建人脸识别系统GUI界面
%
% 使用 uifigure + TabGroup 组织6个功能模块（C-09决策：单文件Tab组织）
% 返回所有UI组件句柄的结构体 h
%
% 窗口大小: 1200×800（5.2节建议）
% 布局: 上部TabGroup(7/8) + 下部日志面板(1/8)

    % ===== 主窗口 =====
    fig = uifigure('Name', '线性代数人脸识别系统', ...
        'Position', [100, 100, 1200, 800], ...
        'CloseRequestFcn', @closeApp);
    h.fig = fig;

    % 顶层布局：上部TabGroup + 下部日志
    mainGrid = uigridlayout(fig, [2, 1]);
    mainGrid.RowHeight = {'1x', 120};
    mainGrid.Padding = 5;

    % ===== TabGroup =====
    h.tabGroup = uitabgroup(mainGrid);
    h.tabGroup.Layout.Row = 1;
    h.tabGroup.Layout.Column = 1;

    % ========================================
    % Tab 1: 数据管理
    % ========================================
    tab1 = uitab(h.tabGroup, 'Title', '数据管理');
    g1 = uigridlayout(tab1, [4, 2]);
    g1.Padding = 10;
    g1.RowHeight = {40, 40, '1x', 40};
    g1.ColumnWidth = {200, '1x'};

    % 第1行：导入按钮 + 路径显示
    h.dm.btnImport = uibutton(g1, 'Text', '导入数据集', 'FontWeight', 'bold');
    h.dm.btnImport.Layout.Row = 1;
    h.dm.btnImport.Layout.Column = [1];
    h.dm.edtPath = uieditfield(g1, 'Text',  'Editable', false, 'Placeholder', '请选择数据集文件夹...');
    h.dm.edtPath.Layout.Row = 1;
    h.dm.edtPath.Layout.Column = [2];

    % 第2行：统计信息
    g1_stats = uigridlayout(g1, [1, 5]);
    g1_stats.Layout.Row = [2];
    g1_stats.Layout.Column = [1, 2];
    g1_stats.ColumnWidth = {'1x', '1x', '1x', '1x', '1x'};
    h.dm.lblTotal = uilabel(g1_stats, 'Text', '总样本: --',  'FontWeight', 'bold', 'FontSize', 11);
    h.dm.lblTotal.Layout.Row = 1;
    h.dm.lblTotal.Layout.Column = [1];
    h.dm.lblTrain = uilabel(g1_stats, 'Text', '训练集: --',  'FontWeight', 'bold', 'FontSize', 11, 'FontColor', [0 0.5 0]);
    h.dm.lblTrain.Layout.Row = 1;
    h.dm.lblTrain.Layout.Column = [2];
    h.dm.lblTest = uilabel(g1_stats, 'Text', '测试集: --',  'FontWeight', 'bold', 'FontSize', 11, 'FontColor', [0.8 0.4 0]);
    h.dm.lblTest.Layout.Row = 1;
    h.dm.lblTest.Layout.Column = [3];
    h.dm.lblPeople = uilabel(g1_stats, 'Text', '人数: --',  'FontWeight', 'bold', 'FontSize', 11);
    h.dm.lblPeople.Layout.Row = 1;
    h.dm.lblPeople.Layout.Column = [4];
    h.dm.lblSize = uilabel(g1_stats, 'Text', '尺寸: 128×128',  'FontSize', 11);
    h.dm.lblSize.Layout.Row = 1;
    h.dm.lblSize.Layout.Column = [5];

    % 第3行：图像预览面板
    previewPanel = uipanel(g1, 'Title', '图像预览');
    previewPanel.Layout.Row = 3;
    previewPanel.Layout.Column = [1, 2];
    gPreview = uigridlayout(previewPanel, [2, 1]);
    gPreview.RowHeight = {30, '1x'};

    % 筛选下拉框
    gFilter = uigridlayout(gPreview, [1, 3]);
    gFilter.Layout.Row = [1];
    gFilter.Layout.Column = [1];
    gFilter.ColumnWidth = {80, '1x', 80};
    t0 = uilabel(gFilter, 'Text', '筛选人员:');
    t0.Layout.Row = 1;
    t0.Layout.Column = [1];
    h.dm.ddPerson = uidropdown(gFilter, 'Items', {'全部'});
    h.dm.ddPerson.Layout.Row = 1;
    h.dm.ddPerson.Layout.Column = [2];
    h.dm.lblPreviewCount = uilabel(gFilter, 'Text', '');
    h.dm.lblPreviewCount.Layout.Row = 1;
    h.dm.lblPreviewCount.Layout.Column = [3];

    % 图像网格（使用UIAxes + imshow）
    h.dm.axPreview = uiaxes(gPreview);
    h.dm.axPreview.Layout.Row = 2;
    h.dm.axPreview.Layout.Column = [1];
    h.dm.axPreview.Visible = 'off';

    % 第4行：导出按钮
    h.dm.btnExport = uibutton(g1, 'Text', '导出划分文件', 'Enable', 'off');
    h.dm.btnExport.Layout.Row = 4;
    h.dm.btnExport.Layout.Column = [1];
    h.dm.lblDmStatus = uilabel(g1, 'Text', '就绪',  'FontColor', [0.3 0.3 0.3]);
    h.dm.lblDmStatus.Layout.Row = 4;
    h.dm.lblDmStatus.Layout.Column = [2];

    % ========================================
    % Tab 2: 预处理
    % ========================================
    tab2 = uitab(h.tabGroup, 'Title', '预处理');
    g2 = uigridlayout(tab2, [1, 2]);
    g2.Padding = 10;
    g2.ColumnWidth = {350, '1x'};

    % 左侧：批量处理 + 参数
    g2Left = uigridlayout(g2, [6, 2]);
    g2Left.Layout.Row = [1];
    g2Left.Layout.Column = [1];
    g2Left.RowHeight = {30, 40, 30, 40, 40, '1x'};
    g2Left.ColumnWidth = {120, '1x'};
    g2Left.Padding = 5;

    t1 = uilabel(g2Left, 'Text', '--- 批量处理 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t1.Layout.Row = 1;
    t1.Layout.Column = [1, 2];
    h.pp.btnBatch = uibutton(g2Left, 'Text', '批量预处理全部', 'FontWeight', 'bold', 'Enable', 'off');
    h.pp.btnBatch.Layout.Row = 2;
    h.pp.btnBatch.Layout.Column = [1, 2];
    h.pp.progBatch = uipanel(g2Left, 'BorderType', 'line', ...
        'BackgroundColor', [0.9 0.9 0.9]);
    h.pp.progBatch.Layout.Row = 3;
    h.pp.progBatch.Layout.Column = [1, 2];
    h.pp.progBatch.Visible = 'off';
    h.pp.progFill = uipanel('Parent', h.pp.progBatch, 'BorderType', 'none', ...
        'BackgroundColor', [0 0.6 0.2], ...
        'Units', 'normalized', 'Position', [0 0 0 1]);
    h.pp.lblBatchStatus = uilabel(g2Left, 'Text', '请先导入数据集');
    h.pp.lblBatchStatus.Layout.Row = 4;
    h.pp.lblBatchStatus.Layout.Column = [1, 2];

    t2 = uilabel(g2Left, 'Text', '目标尺寸:');
    t2.Layout.Row = 5;
    t2.Layout.Column = [1];
    h.pp.numTargetSize = uieditfield(g2Left, 'numeric',  'Value', 128, 'Limits', [32, 256]);
    h.pp.numTargetSize.Layout.Row = 5;
    h.pp.numTargetSize.Layout.Column = [2];

    % 右侧：分步演示
    g2Right = uigridlayout(g2, [5, 1]);
    g2Right.Layout.Row = [1];
    g2Right.Layout.Column = [2];
    g2Right.RowHeight = {30, 40, 40, '1x', 30};
    g2Right.Padding = 5;

    t3 = uilabel(g2Right, 'Text', '--- 分步演示 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t3.Layout.Row = 1;
    t3.Layout.Column = [1];

    g2Select = uigridlayout(g2Right, [1, 3]);
    g2Select.Layout.Row = [2];
    g2Select.Layout.Column = [1];
    g2Select.ColumnWidth = {80, '1x', 80};
    t4 = uilabel(g2Select, 'Text', '选择图像:');
    t4.Layout.Row = 1;
    t4.Layout.Column = [1];
    h.pp.ddDemoImage = uidropdown(g2Select, 'Items', {''});
    h.pp.ddDemoImage.Layout.Row = 1;
    h.pp.ddDemoImage.Layout.Column = [2];
    h.pp.btnSelectImg = uibutton(g2Select, 'Text', '浏览...');
    h.pp.btnSelectImg.Layout.Row = 1;
    h.pp.btnSelectImg.Layout.Column = [3];

    % 步骤导航按钮
    g2Nav = uigridlayout(g2Right, [1, 4]);
    g2Nav.Layout.Row = [3];
    g2Nav.Layout.Column = [1];
    g2Nav.ColumnWidth = {'1x', '1x', '1x', '1x'};
    h.pp.btnPrevStep = uibutton(g2Nav, 'Text', '◀ 上一步');
    h.pp.btnPrevStep.Layout.Row = 1;
    h.pp.btnPrevStep.Layout.Column = [1];
    h.pp.btnNextStep = uibutton(g2Nav, 'Text', '下一步 ▶');
    h.pp.btnNextStep.Layout.Row = 1;
    h.pp.btnNextStep.Layout.Column = [2];
    h.pp.btnResetStep = uibutton(g2Nav, 'Text', '重置');
    h.pp.btnResetStep.Layout.Row = 1;
    h.pp.btnResetStep.Layout.Column = [3];
    h.pp.lblStepName = uilabel(g2Nav, 'Text', '步骤: --',  'FontWeight', 'bold');
    h.pp.lblStepName.Layout.Row = 1;
    h.pp.lblStepName.Layout.Column = [4];

    % 图像显示区域（左右对比）
    g2Img = uigridlayout(g2Right, [1, 2]);
    g2Img.Layout.Row = [4];
    g2Img.Layout.Column = [1];
    g2Img.ColumnWidth = {'1x', '1x'};
    h.pp.axBefore = uiaxes(g2Img);
    h.pp.axBefore.Layout.Row = 1;
    h.pp.axBefore.Layout.Column = [1];
    h.pp.axBefore.Title.String = '处理前';
    h.pp.axBefore.Visible = 'off';
    h.pp.axAfter = uiaxes(g2Img);
    h.pp.axAfter.Layout.Row = 1;
    h.pp.axAfter.Layout.Column = [2];
    h.pp.axAfter.Title.String = '处理后';
    h.pp.axAfter.Visible = 'off';

    h.pp.lblStepDesc = uilabel(g2Right, 'Text', '');
    h.pp.lblStepDesc.Layout.Row = 5;
    h.pp.lblStepDesc.Layout.Column = [1];

    % ========================================
    % Tab 3: PCA特征提取
    % ========================================
    tab3 = uitab(h.tabGroup, 'Title', 'PCA特征提取');
    g3 = uigridlayout(tab3, [1, 2]);
    g3.Padding = 10;
    g3.ColumnWidth = {300, '1x'};

    % 左侧：参数配置 + 训练
    g3Left = uigridlayout(g3, [9, 2]);
    g3Left.Layout.Row = [1];
    g3Left.Layout.Column = [1];
    g3Left.RowHeight = {30, 40, 40, 40, 40, 40, 40, 40, '1x'};
    g3Left.ColumnWidth = {120, '1x'};
    g3Left.Padding = 5;

    t5 = uilabel(g3Left, 'Text', '--- PCA参数配置 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t5.Layout.Row = 1;
    t5.Layout.Column = [1, 2];

    t6 = uilabel(g3Left, 'Text', '配置模式:');
    t6.Layout.Row = 2;
    t6.Layout.Column = [1];
    h.pca.ddMode = uidropdown(g3Left,  'Items', {'主成分数量', '方差贡献率'});
    h.pca.ddMode.Layout.Row = 2;
    h.pca.ddMode.Layout.Column = [2];

    t7 = uilabel(g3Left, 'Text', '主成分数k:');
    t7.Layout.Row = 3;
    t7.Layout.Column = [1];
    h.pca.sldK = uislider(g3Left,  'Limits', [1, 263], 'Value', 50);
    h.pca.sldK.Layout.Row = 3;
    h.pca.sldK.Layout.Column = [2];

    t8 = uilabel(g3Left, 'Text', '方差贡献率:');
    t8.Layout.Row = 4;
    t8.Layout.Column = [1];
    h.pca.sldVar = uislider(g3Left,  'Limits', [80, 99.9], 'Value', 95);
    h.pca.sldVar.Layout.Row = 4;
    h.pca.sldVar.Layout.Column = [2];

    h.pca.btnTrain = uibutton(g3Left, 'Text', '开始PCA训练', 'FontWeight', 'bold', 'Enable', 'off');
    h.pca.btnTrain.Layout.Row = 5;
    h.pca.btnTrain.Layout.Column = [1, 2];
    h.pca.progTrain = uipanel(g3Left, 'BorderType', 'line', ...
        'BackgroundColor', [0.9 0.9 0.9]);
    h.pca.progTrain.Layout.Row = 6;
    h.pca.progTrain.Layout.Column = [1, 2];
    h.pca.progTrain.Visible = 'off';
    h.pca.progFill = uipanel('Parent', h.pca.progTrain, 'BorderType', 'none', ...
        'BackgroundColor', [0 0.6 0.2], ...
        'Units', 'normalized', 'Position', [0 0 0 1]);
    h.pca.lblTrainStatus = uilabel(g3Left, 'Text', '请先完成预处理');
    h.pca.lblTrainStatus.Layout.Row = 7;
    h.pca.lblTrainStatus.Layout.Column = [1, 2];
    h.pca.lblTrainTime = uilabel(g3Left, 'Text', '');
    h.pca.lblTrainTime.Layout.Row = 8;
    h.pca.lblTrainTime.Layout.Column = [1, 2];

    % 右侧：可视化（2×2网格）
    g3Right = uigridlayout(g3, [2, 2]);
    g3Right.Layout.Row = [1];
    g3Right.Layout.Column = [2];
    g3Right.RowHeight = {'1x', '1x'};
    g3Right.ColumnWidth = {'1x', '1x'};
    g3Right.Padding = 5;

    % 平均脸
    panelMean = uipanel(g3Right, 'Title', '平均脸');
    panelMean.Layout.Row = 1;
    panelMean.Layout.Column = [1];
    h.pca.axMeanFace = uiaxes(panelMean, 'Position', [10 10 180 180]);
    h.pca.axMeanFace.Visible = 'off';

    % 特征脸网格
    panelEigen = uipanel(g3Right, 'Title', '特征脸 (前25个主成分)');
    panelEigen.Layout.Row = 1;
    panelEigen.Layout.Column = [2];
    h.pca.axEigenfaces = uiaxes(panelEigen);
    h.pca.axEigenfaces.Visible = 'off';
    h.pca.numEigenCount = uieditfield(panelEigen, 'numeric', ...
        'Value', 25, 'Limits', [1, 100], 'Position', [10 5 60 22]);
    % 贡献率曲线
    panelVar = uipanel(g3Right, 'Title', '方差贡献率');
    panelVar.Layout.Row = 2;
    panelVar.Layout.Column = [1];
    h.pca.axVarCurve = uiaxes(panelVar);

    % 投影系数
    panelProj = uipanel(g3Right, 'Title', '特征空间投影');
    panelProj.Layout.Row = 2;
    panelProj.Layout.Column = [2];
    h.pca.axProjection = uiaxes(panelProj);
    h.pca.ddProjImage = uidropdown(panelProj, 'Items', {''}, ...
        'Position', [10 5 150 22]);
    h.pca.btnProject = uibutton(panelProj, 'Text', '投影', ...
        'Position', [170 5 50 22]);

    % ========================================
    % Tab 4: SVM分类识别
    % ========================================
    tab4 = uitab(h.tabGroup, 'Title', 'SVM分类识别');
    g4 = uigridlayout(tab4, [1, 2]);
    g4.Padding = 10;
    g4.ColumnWidth = {300, '1x'};

    % 左侧：参数 + 训练 + 操作
    g4Left = uigridlayout(g4, [12, 2]);
    g4Left.Layout.Row = [1];
    g4Left.Layout.Column = [1];
    g4Left.RowHeight = {30, 40, 40, 30, 40, 40, 30, 40, 40, 40, 40, '1x'};
    g4Left.ColumnWidth = {110, '1x'};
    g4Left.Padding = 5;

    t9 = uilabel(g4Left, 'Text', '--- SVM超参数 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t9.Layout.Row = 1;
    t9.Layout.Column = [1, 2];

    t10 = uilabel(g4Left, 'Text', '核函数:');
    t10.Layout.Row = 2;
    t10.Layout.Column = [1];
    h.svm.ddKernel = uidropdown(g4Left,  'Items', {'linear', 'rbf', 'poly', 'sigmoid'}, 'Value', 'linear');
    h.svm.ddKernel.Layout.Row = 2;
    h.svm.ddKernel.Layout.Column = [2];

    t11 = uilabel(g4Left, 'Text', '惩罚系数C:');
    t11.Layout.Row = 3;
    t11.Layout.Column = [1];
    h.svm.numC = uieditfield(g4Left, 'numeric',  'Value', 1.0, 'Limits', [0.01, 100]);
    h.svm.numC.Layout.Row = 3;
    h.svm.numC.Layout.Column = [2];

    t12 = uilabel(g4Left, 'Text', '--- 模型训练 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t12.Layout.Row = 4;
    t12.Layout.Column = [1, 2];

    h.svm.btnTrain = uibutton(g4Left, 'Text', '训练SVM模型', 'FontWeight', 'bold', 'Enable', 'off');
    h.svm.btnTrain.Layout.Row = 5;
    h.svm.btnTrain.Layout.Column = [1, 2];
    h.svm.btnCancel = uibutton(g4Left, 'Text', '取消训练', 'Enable', 'off', 'FontColor', [0.8 0 0]);
    h.svm.btnCancel.Layout.Row = 6;
    h.svm.btnCancel.Layout.Column = [1, 2];
    h.svm.progTrain = uipanel(g4Left, 'BorderType', 'line', ...
        'BackgroundColor', [0.9 0.9 0.9]);
    h.svm.progTrain.Layout.Row = 7;
    h.svm.progTrain.Layout.Column = [1, 2];
    h.svm.progTrain.Visible = 'off';
    h.svm.progFill = uipanel('Parent', h.svm.progTrain, 'BorderType', 'none', ...
        'BackgroundColor', [0 0.6 0.2], ...
        'Units', 'normalized', 'Position', [0 0 0 1]);
    h.svm.lblTrainStatus = uilabel(g4Left, 'Text', '请先完成PCA训练');
    h.svm.lblTrainStatus.Layout.Row = 8;
    h.svm.lblTrainStatus.Layout.Column = [1, 2];

    t13 = uilabel(g4Left, 'Text', '--- 识别操作 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t13.Layout.Row = 9;
    t13.Layout.Column = [1, 2];

    h.svm.btnBatchTest = uibutton(g4Left, 'Text', '批量测试集识别', 'Enable', 'off');
    h.svm.btnBatchTest.Layout.Row = 10;
    h.svm.btnBatchTest.Layout.Column = [1, 2];
    h.svm.lblAccuracy = uilabel(g4Left, 'Text', '整体精度: --', ...
        'FontWeight', 'bold', 'FontSize', 14, ...
        'FontColor', [0 0.5 0]);
    h.svm.lblAccuracy.Layout.Row = 11;
    h.svm.lblAccuracy.Layout.Column = [1, 2];

    % 右侧：单张识别 + 混淆矩阵
    g4Right = uigridlayout(g4, [3, 1]);
    g4Right.Layout.Row = [1];
    g4Right.Layout.Column = [2];
    g4Right.RowHeight = {150, '1x', 30};
    g4Right.Padding = 5;

    % 单张识别区
    panelSingle = uipanel(g4Right, 'Title', '单张识别');
    panelSingle.Layout.Row = 1;
    panelSingle.Layout.Column = [1];
    g4Single = uigridlayout(panelSingle, [1, 4]);
    g4Single.ColumnWidth = {80, 120, '1x', 150};
    h.svm.btnSelectTest = uibutton(g4Single, 'Text', '选择图像');
    h.svm.btnSelectTest.Layout.Row = 1;
    h.svm.btnSelectTest.Layout.Column = [1];
    h.svm.axSingleImg = uiaxes(g4Single);
    h.svm.axSingleImg.Layout.Row = 1;
    h.svm.axSingleImg.Layout.Column = [2];
    h.svm.axSingleImg.Visible = 'off';
    h.svm.lblSingleResult = uilabel(g4Single, 'Text', '预测: --', 'FontWeight', 'bold', 'FontSize', 12);
    h.svm.lblSingleResult.Layout.Row = 1;
    h.svm.lblSingleResult.Layout.Column = [3];
    h.svm.lblConfidence = uilabel(g4Single, 'Text', '置信度: --', 'FontSize', 11);
    h.svm.lblConfidence.Layout.Row = 1;
    h.svm.lblConfidence.Layout.Column = [4];

    % 混淆矩阵
    panelCM = uipanel(g4Right, 'Title', '混淆矩阵');
    panelCM.Layout.Row = 2;
    panelCM.Layout.Column = [1];
    h.svm.axConfusion = uiaxes(panelCM);

    % 模型管理按钮
    g4Model = uigridlayout(g4Right, [1, 3]);
    g4Model.Layout.Row = [3];
    g4Model.Layout.Column = [1];
    g4Model.ColumnWidth = {'1x', '1x', '1x'};
    h.svm.btnSave = uibutton(g4Model, 'Text', '保存模型');
    h.svm.btnSave.Layout.Row = 1;
    h.svm.btnSave.Layout.Column = [1];
    h.svm.btnLoad = uibutton(g4Model, 'Text', '加载模型');
    h.svm.btnLoad.Layout.Row = 1;
    h.svm.btnLoad.Layout.Column = [2];

    % ========================================
    % Tab 5: 实时采集识别
    % ========================================
    tab5 = uitab(h.tabGroup, 'Title', '实时采集识别');
    g5 = uigridlayout(tab5, [1, 2]);
    g5.Padding = 10;
    g5.ColumnWidth = {'1x', 300};

    % 左侧：摄像头预览
    g5Left = uigridlayout(g5, [3, 1]);
    g5Left.Layout.Row = [1];
    g5Left.Layout.Column = [1];
    g5Left.RowHeight = {40, '1x', 50};
    g5Left.Padding = 5;

    g5CamCtrl = uigridlayout(g5Left, [1, 3]);
    g5CamCtrl.Layout.Row = [1];
    g5CamCtrl.Layout.Column = [1];
    g5CamCtrl.ColumnWidth = {'1x', '1x', '1x'};
    h.rt.btnOpenCam = uibutton(g5CamCtrl, 'Text', '打开摄像头', 'FontWeight', 'bold');
    h.rt.btnOpenCam.Layout.Row = 1;
    h.rt.btnOpenCam.Layout.Column = [1];
    h.rt.btnCloseCam = uibutton(g5CamCtrl, 'Text', '关闭摄像头', 'Enable', 'off');
    h.rt.btnCloseCam.Layout.Row = 1;
    h.rt.btnCloseCam.Layout.Column = [2];
    t14 = uilabel(g5CamCtrl, 'Text', '跳帧数:', 'FontSize', 10);
    t14.Layout.Row = 1;
    t14.Layout.Column = [3];

    h.rt.axCamera = uiaxes(g5Left);
    h.rt.axCamera.Layout.Row = 2;
    h.rt.axCamera.Layout.Column = [1];
    h.rt.axCamera.Visible = 'off';

    h.rt.btnCapture = uibutton(g5Left, 'Text', '📷 拍照识别', ...
        'FontWeight', 'bold', 'FontSize', 16, ...
        'BackgroundColor', [0.2 0.6 0.2], 'FontColor', 'white', ...
        'Enable', 'off');
    h.rt.btnCapture.Layout.Row = 3;
    h.rt.btnCapture.Layout.Column = [1];

    % 右侧：识别结果 + 预处理预览
    g5Right = uigridlayout(g5, [4, 1]);
    g5Right.Layout.Row = [1];
    g5Right.Layout.Column = [2];
    g5Right.RowHeight = {30, 120, '1x', 30};
    g5Right.Padding = 5;

    t15 = uilabel(g5Right, 'Text', '--- 识别结果 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t15.Layout.Row = 1;
    t15.Layout.Column = [1];

    % 结果展示
    g5Result = uigridlayout(g5Right, [2, 2]);
    g5Result.Layout.Row = [2];
    g5Result.Layout.Column = [1];
    g5Result.RowHeight = {60, 60};
    h.rt.axResultImg = uiaxes(g5Result);
    h.rt.axResultImg.Layout.Row = [1, 2];
    h.rt.axResultImg.Layout.Column = [1];
    h.rt.axResultImg.Visible = 'off';
    h.rt.lblResultName = uilabel(g5Result, 'Text', '姓名: --', 'FontWeight', 'bold', 'FontSize', 14);
    h.rt.lblResultName.Layout.Row = 1;
    h.rt.lblResultName.Layout.Column = [2];
    h.rt.lblResultConf = uilabel(g5Result, 'Text', '置信度: --\n耗时: --', 'FontSize', 11);
    h.rt.lblResultConf.Layout.Row = 2;
    h.rt.lblResultConf.Layout.Column = [2];

    % 预处理缩略图
    panelPreproc = uipanel(g5Right, 'Title', '预处理步骤');
    panelPreproc.Layout.Row = 3;
    panelPreproc.Layout.Column = [1];
    h.rt.axPreprocSteps = uiaxes(panelPreproc);
    h.rt.axPreprocSteps.Visible = 'off';

    h.rt.lblRtStatus = uilabel(g5Right, 'Text', '就绪');
    h.rt.lblRtStatus.Layout.Row = 4;
    h.rt.lblRtStatus.Layout.Column = [1];

    % ========================================
    % Tab 6: 创新模块 (PCA+LDA)
    % ========================================
    tab6 = uitab(h.tabGroup, 'Title', '创新模块');
    g6 = uigridlayout(tab6, [1, 2]);
    g6.Padding = 10;
    g6.ColumnWidth = {300, '1x'};

    % 左侧：模式切换 + LDA操作
    g6Left = uigridlayout(g6, [7, 2]);
    g6Left.Layout.Row = [1];
    g6Left.Layout.Column = [1];
    g6Left.RowHeight = {30, 40, 30, 40, 40, 40, '1x'};
    g6Left.ColumnWidth = {110, '1x'};
    g6Left.Padding = 5;

    t16 = uilabel(g6Left, 'Text', '--- 识别模式 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t16.Layout.Row = 1;
    t16.Layout.Column = [1, 2];

    t17 = uilabel(g6Left, 'Text', '当前模式:');
    t17.Layout.Row = 2;
    t17.Layout.Column = [1];
    h.inn.ddMode = uidropdown(g6Left,  'Items', {'PCA + SVM', 'PCA + LDA + SVM'}, 'Value', 'PCA + SVM');
    h.inn.ddMode.Layout.Row = 2;
    h.inn.ddMode.Layout.Column = [2];

    t18 = uilabel(g6Left, 'Text', '--- LDA操作 ---',  'FontWeight', 'bold', 'FontSize', 12);
    t18.Layout.Row = 3;
    t18.Layout.Column = [1, 2];

    h.inn.btnTrainLDA = uibutton(g6Left, 'Text', '训练LDA模型', 'FontWeight', 'bold', 'Enable', 'off');
    h.inn.btnTrainLDA.Layout.Row = 4;
    h.inn.btnTrainLDA.Layout.Column = [1, 2];
    h.inn.lblLDAStatus = uilabel(g6Left, 'Text', '请先完成PCA训练');
    h.inn.lblLDAStatus.Layout.Row = 5;
    h.inn.lblLDAStatus.Layout.Column = [1, 2];

    h.inn.btnCompare = uibutton(g6Left, 'Text', '精度对比测试', 'Enable', 'off');
    h.inn.btnCompare.Layout.Row = 6;
    h.inn.btnCompare.Layout.Column = [1, 2];

    % 右侧：可视化
    g6Right = uigridlayout(g6, [2, 1]);
    g6Right.Layout.Row = [1];
    g6Right.Layout.Column = [2];
    g6Right.RowHeight = {'1x', '1x'};
    g6Right.Padding = 5;

    % Fisherfaces
    panelFisher = uipanel(g6Right, 'Title', 'Fisherfaces (LDA特征脸)');
    panelFisher.Layout.Row = 1;
    panelFisher.Layout.Column = [1];
    h.inn.axFisherfaces = uiaxes(panelFisher);
    h.inn.axFisherfaces.Visible = 'off';

    % 精度对比
    panelCompare = uipanel(g6Right, 'Title', 'PCA vs PCA+LDA 精度对比');
    panelCompare.Layout.Row = 2;
    panelCompare.Layout.Column = [1];
    h.inn.axCompare = uiaxes(panelCompare);

    % ========================================
    % 底部：日志面板
    % ========================================
    panelLog = uipanel(mainGrid, 'Title', '操作日志');
    panelLog.Layout.Row = 2;
    panelLog.Layout.Column = 1;
    gLog = uigridlayout(panelLog, [1, 2]);
    gLog.ColumnWidth = {'1x', 80};
    h.log.txtPanel = uipanel(gLog, 'BorderType', 'none');
    h.log.txtPanel.Layout.Row = 1;
    h.log.txtPanel.Layout.Column = [1];
    h.log.txtLog = uicontrol('Parent', h.log.txtPanel, ...
        'Style', 'listbox', ...
        'FontSize', 10, ...
        'BackgroundColor', [1 1 1], ...
        'Max', 2, 'Min', 0, ...
        'Units', 'normalized', ...
        'Position', [0 0 1 1]);
    h.log.btnClearLog = uibutton(gLog, 'Text', '清空');
    h.log.btnClearLog.Layout.Row = 1;
    h.log.btnClearLog.Layout.Column = [2];

    % 存储句柄到figure的UserData中
    fig.UserData = h;
end
