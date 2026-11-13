%% Import a YOLO-format dataset and train a custom YOLO v4 detector
% Expected folder layout:
%   datasetRoot/images/{train,val,test}/*.{jpg,png,...}
%   datasetRoot/labels/{train,val,test}/*.txt
% Each YOLO label line is: class_id x_center y_center width height
% Coordinates are normalized to [0,1], class IDs are zero-based.
%
% Edit datasetRoot and classNames below before running. This script saves
% asteroidYoloDataset.mat with MATLAB-compatible tables and metadata.

clear; clc;

datasetRoot = "C:\\path\\to\\your\\dataset"; % <-- EDIT THIS
classNames = ["asteroid"];                       % <-- EDIT for your class IDs
outputMatFile = fullfile(datasetRoot,"asteroidYoloDataset.mat");
trainDetector = true;

assert(isfolder(datasetRoot),"Dataset folder not found: %s",datasetRoot);
assert(~isempty(classNames),"Provide at least one class name.");
classNames = string(classNames(:)');

splitNames = ["train","val","test"];
splitTables = cell(1,3);
for s = 1:numel(splitNames)
    splitTables{s} = importYoloSplit(datasetRoot,splitNames(s),classNames);
end
trainingDataTbl = splitTables{1};
validationDataTbl = splitTables{2};
testDataTbl = splitTables{3};

% Save the source annotations in MATLAB's table format, with one variable
% per class. Each cell contains an N-by-4 [x y width height] pixel matrix.
datasetInfo = struct("sourceFormat","YOLO normalized center-x center-y width height", ...
    "classNames",classNames,"splitNames",splitNames,"bboxFormat","[x y width height] pixels", ...
    "createdOn",datetime("now"));
save(outputMatFile,"trainingDataTbl","validationDataTbl","testDataTbl","classNames","datasetInfo","-v7.3");
fprintf("Saved MATLAB dataset tables to %s\n",outputMatFile);
fprintf("Images: train %d, val %d, test %d\n",height(trainingDataTbl),height(validationDataTbl),height(testDataTbl));

% Tutorial workflow: create image and box-label datastores per split.
imdsTrain = imageDatastore(trainingDataTbl.imageFilename);
bldsTrain = boxLabelDatastore(trainingDataTbl(:,cellstr(classNames)));
imdsValidation = imageDatastore(validationDataTbl.imageFilename);
bldsValidation = boxLabelDatastore(validationDataTbl(:,cellstr(classNames)));
imdsTest = imageDatastore(testDataTbl.imageFilename);
bldsTest = boxLabelDatastore(testDataTbl(:,cellstr(classNames)));
trainingData = combine(imdsTrain,bldsTrain);
validationData = combine(imdsValidation,bldsValidation);
testData = combine(imdsTest,bldsTest);

validateInputData(trainingData);
validateInputData(validationData);
validateInputData(testData);

% Inspect one imported image and its converted boxes before training.
sample = read(trainingData);
figure; imshow(insertShape(sample{1},"Rectangle",sample{2}));
title("Imported YOLO annotations (pixel boxes)");
reset(trainingData);

%% Configure and train as in the MathWorks YOLO v4 tutorial
inputSize = [416 416 3];
rng("default");
trainingDataForEstimation = transform(trainingData,@(d)preprocessData(d,inputSize));
numAnchors = 6;
[anchors,meanIoU] = estimateAnchorBoxes(trainingDataForEstimation,numAnchors); %#ok<NASGU>
[~,order] = sort(anchors(:,1).*anchors(:,2),"descend");
anchors = anchors(order,:);
anchorBoxes = {anchors(1:3,:); anchors(4:6,:)};

detector = yolov4ObjectDetector("tiny-yolov4-coco",classNames,anchorBoxes,InputSize=inputSize);
augmentedTrainingData = transform(trainingData,@augmentData);
options = trainingOptions("adam", ...
    GradientDecayFactor=0.9, SquaredGradientDecayFactor=0.999, ...
    InitialLearnRate=0.001, LearnRateSchedule="none", ...
    MiniBatchSize=4, L2Regularization=0.0005, MaxEpochs=80, ...
    PreprocessingEnvironment="parallel", ResetInputNormalization=true, ...
    Shuffle="every-epoch", VerboseFrequency=20, ValidationFrequency=1000, ...
    CheckpointPath=tempdir, ValidationData=validationData, ...
    OutputNetwork="best-validation-loss");

if trainDetector
    [detector,info] = trainYOLOv4ObjectDetector(augmentedTrainingData,detector,options); %#ok<NASGU>
    save(fullfile(datasetRoot,"asteroidYoloV4Detector.mat"),"detector","info","options","anchors","anchorBoxes","classNames","-v7.3");
    fprintf("Saved trained detector to %s\n",fullfile(datasetRoot,"asteroidYoloV4Detector.mat"));
else
    fprintf("trainDetector is false: import and setup completed; training skipped.\n");
end

% Optional interactive test-set review, matching the tutorial:
% objectDetectorAnalyzer(detector,testData)

function T = importYoloSplit(root,split,classNames)
imageDir = fullfile(root,"images",split);
labelDir = fullfile(root,"labels",split);
assert(isfolder(imageDir),"Missing image split folder: %s",imageDir);
assert(isfolder(labelDir),"Missing label split folder: %s",labelDir);
imds = imageDatastore(imageDir,"IncludeSubfolders",true, ...
    "FileExtensions",[".jpg",".jpeg",".png",".bmp",".tif",".tiff"]);
files = string(imds.Files);
assert(~isempty(files),"No images found in %s",imageDir);
n = numel(files); nClasses = numel(classNames);
boxesByClass = cell(n,nClasses);
for k = 1:n
    info = imfinfo(files(k)); imageH = info.Height; imageW = info.Width;
    [~,stem] = fileparts(files(k)); labelFile = fullfile(labelDir,stem+".txt");
    if ~isfile(labelFile)
        error("Missing label file for image %s: %s",files(k),labelFile);
    end
    raw = strtrim(readlines(labelFile)); raw(raw=="") = [];
    for c = 1:nClasses, boxesByClass{k,c} = zeros(0,4); end
    if isempty(raw), continue; end
    for j = 1:numel(raw)
        vals = sscanf(raw(j),"%f");
        if numel(vals) ~= 5 || any(~isfinite(vals))
            error("Malformed YOLO row in %s, line %d",labelFile,j);
        end
        classId = vals(1);
        if classId < 0 || classId ~= floor(classId) || classId >= nClasses
            error("Class ID %.0f in %s is outside 0..%d. Check classNames order.",classId,labelFile,nClasses-1);
        end
        xc=vals(2); yc=vals(3); bw=vals(4); bh=vals(5);
        if any([xc yc bw bh] < 0) || bw <= 0 || bh <= 0
            error("Invalid normalized box in %s, line %d",labelFile,j);
        end
        % YOLO uses normalized center coordinates; MATLAB uses one-based
        % pixel top-left plus width and height. Clip to image boundaries.
        x1=max(1,(xc-bw/2)*imageW+1); y1=max(1,(yc-bh/2)*imageH+1);
        x2=min(imageW,(xc+bw/2)*imageW); y2=min(imageH,(yc+bh/2)*imageH);
        if x2 < x1 || y2 < y1, error("Box falls outside image in %s, line %d",labelFile,j); end
        b=[floor(x1),floor(y1),max(1,ceil(x2)-floor(x1)),max(1,ceil(y2)-floor(y1))];
        boxesByClass{k,classId+1}(end+1,:)=b; %#ok<AGROW>
    end
end
T = table(files,"VariableNames",{"imageFilename"});
for c=1:nClasses
    safeName=matlab.lang.makeValidName(classNames(c));
    if safeName ~= classNames(c), warning("Class name '%s' converted to table variable '%s'.",classNames(c),safeName); end
    T.(safeName)=boxesByClass(:,c);
end
end

function data = preprocessData(data,targetSize)
for ii=1:size(data,1)
    I=data{ii,1}; oldSize=size(I); I=im2single(imresize(I,targetSize(1:2)));
    bboxes=bboxresize(data{ii,2},targetSize(1:2)./oldSize(1:2));
    data(ii,1:2)={I,bboxes};
end
end

function data = augmentData(A)
data=cell(size(A));
for ii=1:size(A,1)
    I=A{ii,1}; bboxes=A{ii,2}; labels=A{ii,3}; sz=size(I);
    if numel(sz)==3 && sz(3)==3
        I=jitterColorHSV(I,contrast=0.0,Hue=0.1,Saturation=0.2,Brightness=0.2);
    end
    tform=randomAffine2d(XReflection=true,Scale=[1 1.1]);
    rout=affineOutputView(sz,tform,BoundsStyle="centerOutput");
    I=imwarp(I,tform,OutputView=rout);
    [bboxes,indices]=bboxwarp(bboxes,tform,rout,OverlapThreshold=0.25);
    labels=labels(indices);
    if isempty(indices), data(ii,:)=A(ii,:); else, data(ii,:)={I,bboxes,labels}; end
end
end
