%[text] # Gesture Recognition using Videos and Deep Learning
%[text] This example first shows how to perform gesture recognition using a pretrained SlowFast \[[1](internal:DDAF45F5)\] video classifier and then shows how to use transfer learning to train a classifier on a custom gesture recognition data set. 
%%
%[text] ## Overview
%[text] Vision-based human gesture recognition involves predicting a gesture, such as waving hello, sign language gestures, or clapping, using a set of video frames. One of the appealing features of gesture recognition is that they make it possible for humans to communicate with computers and devices without the need for an external input equipment such as a mouse or a remote control. Gesture recognition from videos has many applications, such as control of consumer electronics and mechanical systems, robot learning, and computer games. For example, online prediction of multiple actions for incoming videos from multiple cameras can be important for robot learning. Compared to image classification, human gesture recognition using videos is challenging to model because of the inaccurate ground truth data for video data sets, the variety of gestures that actors in a video can perform, the heavily class imbalanced data sets, and the large amount of data required to train a robust classifier from scratch. Deep learning techniques, such as SlowFast two pathway convolutional networks [\[1\]](internal:DDAF45F5), have shown improved performance on smaller data sets using transfer learning with networks pretrained on large video activity recognition data sets.
%[text] This example requires the Computer Vision Toolbox™ Model for SlowFast Video Classification. You can install the Computer Vision Toolbox Model for SlowFast Video Classification from Add-On Explorer. For more information about installing add-ons, see [Get and Manage Add-Ons](docid:matlab_env#buytlwx).
%%
%[text] ## Load Pretrained SlowFast Video Classifier
%[text] Download the pretrained SlowFast video classifier along with a video file on which to perform gesture recognition. The size of the downloaded zip file is around 245 MB.
downloadFolder = fullfile(tempdir,"gesture");
if ~isfolder(downloadFolder)
    mkdir(downloadFolder);
end

zipFile = "slowFastPretrained_fourClasses.zip";

if ~isfile(fullfile(downloadFolder,zipFile))
    disp('Downloading the pretrained network...');
    downloadURL = "https://ssd.mathworks.com/supportfiles/vision/data/" + zipFile;    
    zipFile = fullfile(downloadFolder,zipFile);
    websave(zipFile,downloadURL);
    unzip(zipFile,downloadFolder);
    disp("Downloaded.")
end
%[text] Load the pretrained SlowFast video classifier.
pretrainedDataFile = fullfile(downloadFolder,"slowFastPretrained_fourClasses.mat");
pretrained = load(pretrainedDataFile);
slowFastClassifier = pretrained.data.slowFast;
%%
%[text] ## Classify Gestures in a Video Sequence
%[text] Display the class label names of the pretrained video classifier.
classes = slowFastClassifier.Classes %[output:440a126d]
%[text] Read and display the video `waving-hello.avi` using `VideoReader` and `vision.VideoPlayer`.
videoFilename = fullfile(downloadFolder,"waving-hello.avi");

videoReader = VideoReader(videoFilename);
videoPlayer = vision.VideoPlayer;
videoPlayer.Name = "waving-hello";

while hasFrame(videoReader)
   frame = readFrame(videoReader);
   step(videoPlayer,frame);
end
release(videoPlayer);
%[text] Choose 10 randomly selected video sequences to classify the video, to uniformly cover the entirety of the file to find the action class that is predominant in the video.
numSequences = 10;
%[text] Classify the video file using the `classifyVideoFile` function.
[gestureLabel,score] = classifyVideoFile(slowFastClassifier,videoFilename,NumSequences=numSequences) %[output:0d3b8a16] %[output:5c468cac]
%[text] The classification can also be applied to a streaming video. To learn how to classify a streaming webcam video, see [Classify Streaming Webcam Video Using A Video Classifier](docid:vision_ug#mw_d1faa40c-a545-45ad-a17a-7cadb279ed51).
%%
%[text] ## Load Training Data
%[text] This example trains a SlowFast video classification network using downloadable gesture data set that contains four gestures: `"clapping","wavingHello","somethingElse", and "noAction"`. The data set contains videos that are labeled using a Video Labeler and the corresponding ground truth data.
%[text] Create directories to store the ground truth training data.
groundTruthFolder = fullfile(downloadFolder,"groundTruthFolder");
if ~isfolder(groundTruthFolder)
    mkdir(groundTruthFolder);
end
%[text] Download the data set and extract the zip archive into the `downloadFolder`.
zipFile = 'videoClipsAndSceneLabels.zip';

if ~isfile(fullfile(groundTruthFolder,zipFile))
    disp('Downloading the ground truth training data...');
    downloadURL = "https://ssd.mathworks.com/supportfiles/vision/data/" + zipFile;
    zipFile = fullfile(groundTruthFolder,zipFile);
    websave(zipFile,downloadURL);
    unzip(zipFile,groundTruthFolder);
end
%%
%[text] ### Extract Training Video Sequences
%[text] To train a video classifier, you need a collection of videos and its corresponding collection of scene labels. Use the helper function extractVideoScenes, defined at the end of this example, to extract labeled video scenes from the ground truth data and write them to disk as separate video files. To learn more about extracting training data from videos, see [Extract Training Data for Video Classification](docid:vision_ug#mw_9a4c187d-ce70-4657-ac90-fa37573e7f05).
groundTruthFolder = fullfile(downloadFolder,"groundTruthFolder");
trainingFolder = fullfile(downloadFolder,"videoScenes");

extractVideoScenes(groundTruthFolder,trainingFolder,classes); %[output:4d600179]
%[text] A total of 40 video scenes are extracted from the downloaded ground truth data.
%%
%[text] ### Load Data Set
%[text] This example uses a datastore to read the videos scenes and labels extracted from the ground truth data. 
%[text] Specify the number of video frames the datastore should be configured to output for each time data is read from the datastore. 
numFrames = 16;
%[text] A value of 16 is used here to balance memory usage and classification time. Common values to consider are 8, 16, 32, 64, or 128. Using more frames helps capture additional temporal information, but requires more memory. Empirical analysis is required to determine the optimal number of frames. 
%[text] Next, specify the height and width of the frames the datastore should be configured to output. The datastore automatically resizes the raw video frames to the specified size to enable batch processing of multiple video sequences. 
frameSize = [112,112];
%[text] A value of \[112 112\] is used to capture longer temporal relationships in the video scene which help classify gestures with long time durations. Common values for the size are \[112 112\], \[224 224\], or \[256 256\]. Smaller sizes enable the use of more video frames at the cost of memory usage, processing time, and spatial resolution. As with the number of frames, empirical analysis is required to determine the optimal values.
%[text] Specify the number of channels as 3, as the videos are RGB.
numChannels = 3;
%[text] Use the helper function, `createFileDatastore`, to configure a `FileDatastore` for loading the data. The helper function is listed at the end of this example.
isDataForTraining = true;
dsTrain = createFileDatastore(trainingFolder,numFrames,numChannels,classes,isDataForTraining);
%%
%[text] ## Configure SlowFast Video Classifier
%[text] Create a SlowFast video classifier for transfer learning by using the `slowFastVideoClassifier` function. The `slowFastVideoClassifier` function creates a SlowFast video classifier object that is pretrained on the Kinetics-400 data set \[[2](internal:M_AE79BD07)\].
%[text] Specify ResNet-50 as the base network convolution neural network 3D architecture for the SlowFast classifier.
baseNetwork = "resnet50-3d";
%[text] Specify the input size for the SlowFast video classifier.
inputSize = [frameSize,numChannels,numFrames];
%[text] Create a SlowFast video classifier by specifying the classes for the gesture data set and the network input size.
slowFast = slowFastVideoClassifier(baseNetwork,string(classes),InputSize=inputSize);
%[text] Specify a model name for the video classifier.
slowFast.ModelName = "Gesture Recognizer Using Deep Learning";
%%
%[text] ## Prepare Data for Training
%[text] Data augmentation provides a way to use limited data sets for training. Augmentation on video data must be the same for a collection of frames based on the network input size. Minor changes, such as translation, cropping, or transforming an image, provide, new, distinct, and unique images that you can use to train a robust video classifier. Datastores are a convenient way to read and augment collections of data. Augment the training video data by using the `augmentVideo` supporting function, defined at the end of this example.
dsTrain = transform(dsTrain,@augmentVideo);
%[text] Preprocess the training video data to resize to the SlowFast video classifier input size, by using the `preprocessVideoClips`, defined at the end of this example. Specify the `InputNormalizationStatistics` property of the video classifier and input size to the preprocessing function as field values in a struct, `preprocessInfo`. The `InputNormalizationStatistics` property is used to rescale the video frames between 0 and 1, and then normalize the rescaled data using mean and standard deviation. The input size is used to resize the video frames using `imresize` based on the `SizingOption` value in the `info` struct. Alternatively, you could use `"randomcrop"` or `"centercrop"` as values for `SizingOption` to random crop or center crop the input data to the input size of the video classifier.
preprocessInfo.Statistics   = slowFast.InputNormalizationStatistics;
preprocessInfo.InputSize    = inputSize;
preprocessInfo.SizingOption = "resize";

dsTrain = transform(dsTrain,@(data)preprocessVideoClips(data,preprocessInfo));
%%
%[text] ## Train SlowFast Video Classifier
%[text] This section of the example shows how the video classifier shown above is trained using transfer learning. Set the `doTraining` variable to `false` to use the pretrained video classifier without having to wait for training to complete. Alternatively, if you want to train the video classifier, set the `doTraining` variable to `true`.
doTraining = false;
%%
%[text] ### Define Model Gradients Function
%[text] The `modelGradients` function, listed at the end of this example, takes as input the SlowFast video classifier `slowFast`, a mini-batch of input data `dlRGB`, and a mini-batch of ground truth label data `dlY`. The function returns the training loss value, the gradients of the loss with respect to the learnable parameters of the classifier, and the mini-batch accuracy of the classifier.
%[text] The loss is calculated by computing the cross-entropy loss of the predictions from video classifier. The output predictions of the network are probabilities between 0 and 1 for each of the classes.
%[text]  $predictions = forward(slowFast,dlRGB);$
%[text]  $loss = crossentropy(predictions)$
%[text] The accuracy of the classifier is calculated by comparing the classifier `predictions` to the ground truth label of the inputs, `dlY`.
%%
%[text] ### Specify Training Options
%[text] Train with a mini-batch size of 5 for 600 iterations. Specify the iteration after which to save the model with the best mini-batch loss by using the `SaveBestAfterIteration` parameter.
%[text] Specify the cosine-annealing learning rate schedule \[[3](internal:M_F7A14033)\] parameters:
%[text] - A minimum learning rate of 1e-4.
%[text] - A maximum learning rate of 1e-3.
%[text] - Cosine number of iterations of 200, 300, and 400, after which the learning rate schedule cycle restarts. The option `CosineNumIterations` defines the width of each cosine cycle. \
%[text] Specify the parameters for SGDM optimization. Initialize the SGDM optimization parameters at the beginning of the training:
%[text] - A momentum of 0.9.
%[text] - An initial velocity parameter initialized as `[]`.
%[text] - An L2 regularization factor of 0.0005. \
%[text] Specify to dispatch the data in the background using a parallel pool. If `DispatchInBackground` is set to true, open a parallel pool with the specified number of parallel workers, and create a `DispatchInBackgroundDatastore`, provided as part of this example, that dispatches the data in the background to speed up training using asynchronous data loading and preprocessing. By default, this example uses a GPU if one is available. Otherwise, it uses a CPU. Using a GPU requires Parallel Computing Toolbox™ and a CUDA® enabled NVIDIA® GPU. For information about the supported compute capabilities, see [GPU Support by Release](docid:distcomp_ug#mw_57e04559-0b60-42d5-ad55-e77ec5f5865f).
params.Classes = classes;
params.MiniBatchSize = 5;
params.NumIterations = 600;
params.CosineNumIterations = [100 200 300];
params.SaveBestAfterIteration = 400;
params.MinLearningRate = 1e-4;
params.MaxLearningRate = 1e-3;
params.Momentum = 0.9;
params.Velocity = [];
params.L2Regularization = 0.0005;
params.ProgressPlot = false;
params.Verbose = true;
params.DispatchInBackground = false;
params.NumWorkers = 12; % Sólo se usa si DispatchInBackground=true
%%
%[text] Train the SlowFast video classifier using the video data. 
%[text] For each epoch:
%[text] - Shuffle the data before looping over mini-batches of data.
%[text] - Use `minibatchqueue` to loop over the mini-batches. The supporting function `createMiniBatchQueue`, listed at the end of this example, uses the given training datastore to create a `minibatchqueue`.
%[text] - Display the loss and accuracy results for each epoch using the supporting function `displayVerboseOutputEveryEpoch`, listed at the end of this example. \
%[text] For each mini-batch:
%[text] - Convert the video data and the labels to `dlarray` objects with the underlying type single.
%[text] - To enable processing the time dimension of the video data using the SlowFast video classifier specify the temporal sequence dimension, `"T"`. Specify the dimension labels `"SSCTB"` (spatial, spatial, channel, temporal, batch) for the video data, and `"CB"` for the label data. \
%[text] The `minibatchqueue` object uses the supporting function `batchVideo`, listed at the end of this example, to batch the RGB video data.
params.ModelFilename = "slowFastPretrained_fourClasses.mat";
if doTraining
    epoch = 1;
    bestLoss = realmax;
    accTrain = [];
    lossTrain = [];

    iteration = 1;
    start = tic;
    trainTime = start;
    shuffled = shuffleTrainDs(dsTrain);

    % Number of outputs is two: One for RGB frames, and one for ground truth labels.
    numOutputs = 2;
    mbq = createMiniBatchQueue(shuffled, numOutputs, params);
    
    % Use the initializeTrainingProgressPlot and initializeVerboseOutput
    % supporting functions, listed at the end of the example, to initialize
    % the training progress plot and verbose output to display the training
    % loss, training accuracy, and validation accuracy.
    plotters = initializeTrainingProgressPlot(params);
    initializeVerboseOutput(params);

    while iteration <= params.NumIterations

        % Iterate through the data set.
        [dlX1,dlY] = next(mbq);

        % Evaluate the model gradients and loss using dlfeval.
        [gradients,loss,acc,state] = ...
            dlfeval(@modelGradients,slowFast,dlX1,dlY);

        % Accumulate the loss and accuracies.
        lossTrain = [lossTrain, loss];
        accTrain = [accTrain, acc];

        % Update the network state.
        slowFast.State = state;

        % Update the gradients and parameters for the video classifier
        % using the SGDM optimizer.
        [slowFast,params.Velocity,learnRate] = ...
            updateLearnables(slowFast,gradients,params,params.Velocity,iteration);

        if ~hasdata(mbq) || iteration == params.NumIterations
            % Current epoch is complete. Do validation and update progress.
            trainTime = toc(trainTime);

            accTrain = mean(accTrain);
            lossTrain = mean(lossTrain);

            % Update the training progress.
            displayVerboseOutputEveryEpoch(params,start,learnRate,epoch,iteration,...
                accTrain,lossTrain,trainTime);
            updateProgressPlot(params,plotters,epoch,iteration,start,lossTrain,accTrain);

            % Save the trained video classifier and the parameters, that gave 
            % the best training loss so far. Use the saveData supporting function,
            % listed at the end of this example.
            bestLoss = saveData(slowFast,bestLoss,iteration,lossTrain,params);
        end

        if ~hasdata(mbq) && iteration < params.NumIterations
            % Current epoch is complete. Initialize the training loss, accuracy
            % values, and minibatchqueue for the next epoch.
            accTrain = [];
            lossTrain = [];
            
            epoch = epoch + 1;
            trainTime = tic;
            shuffled = shuffleTrainDs(dsTrain);
            mbq = createMiniBatchQueue(shuffled, numOutputs, params);            
        end

        iteration = iteration + 1;
    end

    % Display a message when training is complete.
    endVerboseOutput(params);

    disp("Model saved to: " + params.ModelFilename);
end
%%
%[text] ## Evaluate SlowFast Video Classifier
%[text] To evaluate the accuracy of the trained SlowFast video classifier, set the `isDataForTraining` variable to false and create a `fileDatastore`. Note that data augmentation is not applied to the evaluation data. Ideally, test and evaluation data should be representative of the original data and is left unmodified for unbiased evaluation.
isDataForTraining = false;
dsEval = createFileDatastore(trainingFolder,numFrames,numChannels,classes,isDataForTraining);
dsEval = transform(dsEval,@(data)preprocessVideoClips(data,preprocessInfo));
%[text] Load the best model saved during training or use the pretrained model.
if doTraining
    transferLearned = load(params.ModelFilename);
    slowFastClassifier = transferLearned.data.slowFast;
end
%[text] Create a `minibatchqueue` object to load batches of the test data.
numOutputs = 2;
mbq = createMiniBatchQueue(dsEval,numOutputs,params);
%[text] For each batch of evaluation data, make predictions using the SlowFast video classifier, and compute the prediction accuracy using a confusion matrix.
numClasses = numel(params.Classes);
cmat = sparse(numClasses,numClasses);

while hasdata(mbq)
    [dlVideo,dlY] = next(mbq);

    % Computer the predictions of the trained SlowFast 
    % video classifier.
    dlYPred = predict(slowFastClassifier,dlVideo);
    dlYPred = squeezeIfNeeded(dlYPred,dlY);

    % Aggregate the confusion matrix by using the maximum
    % values of the prediction scores and the ground truth labels.
    [~,YTest] = max(dlY,[],1);
    [~,YPred] = max(dlYPred,[],1);
    cmat = aggregateConfusionMetric(cmat,YTest,YPred);
end
%[text] Compute the average clip classification accuracy for the trained SlowFast video classifier.
evalClipAccuracy = sum(diag(cmat))./sum(cmat,"all") %[output:99e916d3]
%[text] Display the confusion matrix.
figure %[output:61399c46]
chart = confusionchart(cmat,classes); %[output:61399c46]
%[text] The SlowFast video classifier that is pretrained on the Kinetics-400 data set \[[2](internal:M_AE79BD07)\], provides strong performance for human gesture recognition on transfer learning. The above training was run on 24GB Titan-X GPU for about 60 minutes. When training from scratch on a small gesture recognition video data set, the training time and convergence takes much longer than the pretrained video classifier. Transer learning using the Kinetics-400 pretrained SlowFast video classifier also avoids overfitting the classifier when ran for larger number of epochs on such a small gesture recognition video data set. To learn more about video recognition using deep learning, see [Getting Started with Video Classification Using Deep Learning](docid:vision_ug#mw_0931e976-7a95-4b0d-8fa5-be50fd9f8fbe).
%%
%[text] ## Supporting Functions
%[text] #### `createFileDatastore`
%[text] The `createFileDatastore` function creates a `FileDatastore` object using the given folder name. The `FileDatastore` object reads the data in `'partialfile'` mode, so every read can return partially read frames from videos. This feature helps with reading large video files, if all of the frames do not fit in memory.
function datastore = createFileDatastore(trainingFolder,numFrames,numChannels,classes,isDataForTraining)
    readFcn = @(f,u)readVideo(f,u,numFrames,numChannels,classes,isDataForTraining);
    datastore = fileDatastore(trainingFolder,...
        'IncludeSubfolders',true,...
        'FileExtensions','.avi',...
        'ReadFcn',readFcn,...
        'ReadMode','partialfile');
end
%[text] #### `shuffleTrainDs`
%[text] The `shuffleTrainDs` function shuffles the files present in the training datastore, `dsTrain`.

function shuffled = shuffleTrainDs(dsTrain)
shuffled = copy(dsTrain);
transformed = isa(shuffled, 'matlab.io.datastore.TransformedDatastore');
if transformed
    files = shuffled.UnderlyingDatastores{1}.Files;
else 
    files = shuffled.Files;
end
n = numel(files);
shuffledIndices = randperm(n);  
if transformed
    shuffled.UnderlyingDatastores{1}.Files = files(shuffledIndices);
else
    shuffled.Files = files(shuffledIndices);
end

reset(shuffled);

end
%[text] #### `readVideo`
%[text] The `readVideo` function reads video frames, and the corresponding label values for a given video file. During training, the read function reads the specific number of frames as per the network input size, with a randomly chosen starting frame. During testing, all the frames are sequentially read. The video frames are resized to the required classifier network input size for training, and for testing and validation.
function [data,userdata,done] = readVideo(filename,userdata,numFrames,numChannels,classes,isDataForTraining)
    if isempty(userdata)
        userdata.reader      = VideoReader(filename);
        userdata.batchesRead = 0;
        
        userdata.label = getLabel(filename,classes);

        totalFrames = floor(userdata.reader.Duration * userdata.reader.FrameRate);
        totalFrames = min(totalFrames, userdata.reader.NumFrames);
        userdata.totalFrames = totalFrames;
        userdata.datatype = class(read(userdata.reader,1));
    end
    reader      = userdata.reader;
    totalFrames = userdata.totalFrames;
    label       = userdata.label;
    batchesRead = userdata.batchesRead;

    if isDataForTraining
        video = readForTraining(reader,numFrames,totalFrames);
    else
        video = readForEvaluation(reader,userdata.datatype,numChannels,numFrames,totalFrames);
    end   

    data = {video, label};

    batchesRead = batchesRead + 1;

    userdata.batchesRead = batchesRead;

    if numFrames > totalFrames
        numBatches = 1;
    else
        numBatches = floor(totalFrames/numFrames);
    end
    % Set the done flag to true, if the reader has read all the frames or
    % if it is training.
    done = batchesRead == numBatches || isDataForTraining;
end
%[text] #### `readForTraining`
%[text] The `readForTraining` function reads the video frames for training the video classifier. The function reads the specific number of frames as per the network input size, with a randomly chosen starting frame. If there are not enough frames left over, the video sequence is repeated to pad the required number of frames.
function video = readForTraining(reader,numFrames,totalFrames)
    if numFrames >= totalFrames
        startIdx = 1;
        endIdx = totalFrames;
    else
        startIdx = randperm(totalFrames - numFrames + 1);
        startIdx = startIdx(1);
        endIdx = startIdx + numFrames - 1;
    end
    video = read(reader,[startIdx,endIdx]);
    if numFrames > totalFrames
        % Add more frames to fill in the network input size.
        additional = ceil(numFrames/totalFrames);
        video = repmat(video,1,1,1,additional);
        video = video(:,:,:,1:numFrames);
    end
end
%[text] #### `readForEvaluation`
%[text] The `readForEvaluation` function reads the video frames for evaluating the trained video classifier. The function reads the specific number of frames sequentially as per the network input size. If there are not enough frames left over, the video sequence is repeated to pad the required number of frames.
function video = readForEvaluation(reader,datatype,numChannels,numFrames,totalFrames)
    H = reader.Height;
    W = reader.Width;
    toRead = min([numFrames,totalFrames]);
    video = zeros([H,W,numChannels,toRead],datatype);
    frameIndex = 0;
    while hasFrame(reader) && frameIndex < numFrames
        frame = readFrame(reader);
        frameIndex = frameIndex + 1;
        video(:,:,:,frameIndex) = frame;
    end
    
    if frameIndex < numFrames
        video = video(:,:,:,1:frameIndex);    
        additional = ceil(numFrames/frameIndex);
        video = repmat(video,1,1,1,additional);
        video = video(:,:,:,1:numFrames);       
    end
end
%[text] #### `getLabel`
%[text] The `getLabel` function obtains the label name from the full path of a filename. The label for a file is the folder in which it exists. For example, for a file path such as `"/path/to/data set/clapping/video_0001.avi"`, the label name is `"clapping"`.
function label = getLabel(filename,classes)
    folder = fileparts(string(filename));
    [~,label] = fileparts(folder);
    label = categorical(string(label),string(classes));
end
%[text] #### `augmentVideo`
%[text] The `augmentVideo` function augments the video frames for training the video classifier. The function augments a video sequence with the same augmentation technique provided by the `augmentTransform` function.
function data = augmentVideo(data)
    numClips = size(data,1);
    for ii = 1:numClips
        video = data{ii,1};
        % HxWxC
        sz = size(video,[1,2,3]);
        % One augment fcn per clip
        augmentFcn = augmentTransform(sz);
        data{ii,1} = augmentFcn(video);
    end
end
%[text] #### `augmentTransform`
%[text] The `augmentTransform` function creates an augmentation method with random left-right flipping and scaling factors.
function augmentFcn = augmentTransform(sz)
% Randomly flip and scale the image.
tform = randomAffine2d('XReflection',true,'Scale',[1 1.1]);
rout = affineOutputView(sz,tform,'BoundsStyle','CenterOutput');

augmentFcn = @(data)augmentData(data,tform,rout);

    function data = augmentData(data,tform,rout)
        data = imwarp(data,tform,'OutputView',rout);
    end
end
%[text] #### `preprocessVideoClips`
%[text] The `preprocessVideoClips` function preprocesses the training video data to resize to the SlowFast video classifier input size. It takes the `InputNormalizationStatistics` and the `InputSize` properties of the video classifier in a struct, `info`. The `InputNormalizationStatistics` property is used to rescale the video frames between 0 and 1, and then normalize the rescaled data using mean and standard deviation. The input size is used to resize the video frames using `imresize` based on the `SizingOption` value in the `info` struct. Alternatively, you could use `"randomcrop"` or `"centercrop"` as values for `SizingOption` to random crop or center crop the input data to the input size of the video classifier.
function data = preprocessVideoClips(data, info)
    inputSize = info.InputSize(1:2);
    sizingOption = info.SizingOption;
    switch sizingOption
        case "resize"
            sizingFcn = @(x)imresize(x,inputSize);
        case "randomcrop"
            sizingFcn = @(x)cropVideo(x,@randomCropWindow2d,inputSize);
        case "centercrop"
            sizingFcn = @(x)cropVideo(x,@centerCropWindow2d,inputSize);
    end
    numClips = size(data,1);

    minValue  = info.Statistics.Min;
    maxValue  = info.Statistics.Max;
    meanValue = info.Statistics.Mean;
    stdValue  = info.Statistics.StandardDeviation;

    minValue  = reshape(minValue,1,1,3);
    maxValue  = reshape(maxValue,1,1,3);
    meanValue = reshape(meanValue,1,1,3);
    stdValue  = reshape(stdValue,1,1,3);

    for ii = 1:numClips
        video = data{ii,1};
        resized = sizingFcn(video);

        % Cast the input to single.
        resized = single(resized);

        % Rescale the input between 0 and 1.
        resized = rescale(resized,0,1,InputMin=minValue,InputMax=maxValue);

        % Normalize using mean and standard deviation.
        resized = resized - meanValue;
        resized = resized./stdValue;
        data{ii,1} = resized;
    end

    function outData = cropVideo(data,cropFcn,inputSize)
        imsz = size(data,[1,2]);
        cropWindow = cropFcn(imsz,inputSize);
        numBatches = size(data,4);
        sz = [inputSize, size(data,3),numBatches];
        outData = zeros(sz,'like',data);
        for b = 1:numBatches
            outData(:,:,:,b) = imcrop(data(:,:,:,b),cropWindow);
        end
    end
end
%[text] #### `createMiniBatchQueue`
%[text] The `createMiniBatchQueue` function creates a `minibatchqueue` object that provides `miniBatchSize` amount of data from the given datastore. It also creates a `DispatchInBackgroundDatastore` if a parallel pool is open.

function mbq = createMiniBatchQueue(datastore, numOutputs, params)
if params.DispatchInBackground && isempty(gcp('nocreate'))
    % Start a parallel pool, if DispatchInBackground is true, to dispatch
    % data in the background using the parallel pool.
    c = parcluster('local');
    c.NumWorkers = params.NumWorkers;
    parpool('local',params.NumWorkers);
end
p = gcp('nocreate');
if ~isempty(p)
    datastore = DispatchInBackgroundDatastore(datastore, p.NumWorkers);
end

inputFormat(1:numOutputs-1) = "SSCTB";
outputFormat = "CB";
mbq = minibatchqueue(datastore, numOutputs, ...
    "MiniBatchSize", params.MiniBatchSize, ...
    "MiniBatchFcn", @batchVideo, ...
    "MiniBatchFormat", [inputFormat,outputFormat]);
end
%[text] #### `batchVideo`
%[text] The `batchVideo` function batches the video, and the label data from cell arrays. It uses `onehotencode` function to encode ground truth categorical labels into one-hot arrays. The one-hot encoded array contains a `1` in the position corresponding to the class of the label, and `0` in every other position.
function [video,labels] = batchVideo(video,labels)
% Batch dimension: 5
video = cat(5,video{:});

% Batch dimension: 2
labels = cat(2,labels{:});

% Feature dimension: 1
labels = onehotencode(labels,1);
end
%[text] #### `modelGradients`
%[text] The `modelGradients` function takes as input a mini-batch of RGB data `dlRGB`, and the corresponding target `dlY`, and returns the corresponding loss, the gradients of the loss with respect to the learnable parameters, and the training accuracy. To compute the gradients, evaluate the `modelGradients` function using the `dlfeval` function in the training loop.
function [gradientsRGB,loss,acc,stateRGB] = modelGradients(slowFast,dlRGB,dlY)
[dlYPredRGB,stateRGB] = forward(slowFast,dlRGB);
dlYPred = squeezeIfNeeded(dlYPredRGB,dlY);

loss = crossentropy(dlYPred,dlY);

gradientsRGB = dlgradient(loss,slowFast.Learnables);

% Calculate the accuracy of the predictions.
[~,YTest] = max(dlY,[],1);
[~,YPred] = max(dlYPred,[],1);

acc = gather(extractdata(sum(YTest == YPred)./numel(YTest)));
end
%[text] #### `squeezeIfNeeded`
%[text] The `squeezeIfNeeded` function takes as the predicted scores, `dlYPred` and corresponding target `Y`, and returns the predicted scores `dlYPred`, after squeezing the singleton dimensions, if there are any.
function dlYPred = squeezeIfNeeded(dlYPred,Y)
if ~isequal(size(Y),size(dlYPred))
    dlYPred = squeeze(dlYPred);
    dlYPred = dlarray(dlYPred,dims(Y));
end
end
%[text] #### `updateLearnables`
%[text] The `updateLearnables` function updates the learnable parameters of the SlowFast video classifier with gradients and other parameters using SGDM optimization function `sgdmupdate`.
function [slowFast,velocity,learnRate] = updateLearnables(slowFast,gradients,params,velocity,iteration)
    % Determine the learning rate using the cosine-annealing learning rate schedule.
    learnRate = cosineAnnealingLearnRate(iteration, params);

    % Apply L2 regularization to the weights.
    learnables = slowFast.Learnables;
    idx = learnables.Parameter == "Weights";
    gradients(idx,:) = dlupdate(@(g,w) g + params.L2Regularization*w,gradients(idx,:),learnables(idx,:));

    % Update the network parameters using the SGDM optimizer.
    [slowFast, velocity] = sgdmupdate(slowFast,gradients,velocity,learnRate,params.Momentum);
end

%[text] #### `cosineAnnealingLearnRate`
%[text] The `cosineAnnealingLearnRate` function computes the learning rate based on the current iteration number, minimum learning rate, maximum learning rate, and number of iterations for annealing \[[3](internal:M_F7A14033)\].
function lr = cosineAnnealingLearnRate(iteration,params)
    if iteration == params.NumIterations
        lr = params.MinLearningRate;
        return;
    end
    cosineNumIter = [0, params.CosineNumIterations];
    csum = cumsum(cosineNumIter);
    block = find(csum >= iteration, 1,'first');
    cosineIter = iteration - csum(block - 1);
    annealingIteration = mod(cosineIter,cosineNumIter(block));
    cosineIteration = cosineNumIter(block);
    minR = params.MinLearningRate;
    maxR = params.MaxLearningRate;
    cosMult = 1 + cos(pi * annealingIteration / cosineIteration);
    lr = minR + ((maxR - minR) *  cosMult / 2);
end
%[text] #### `aggregateConfusionMetric`
%[text] The `aggregateConfusionMetric` function incrementally fills a confusion matrix based on the predicted results `YPred` and the expected results `YTest`.
function cmat = aggregateConfusionMetric(cmat,YTest,YPred)
YTest = gather(extractdata(YTest));
YPred = gather(extractdata(YPred));
[m,n] = size(cmat);
cmat = cmat + full(sparse(YTest,YPred,1,m,n));
end
%[text] #### `saveData`
%[text] The `saveData` function saves the given SlowFast video classifier, loss, and other training parameters to a MAT-file.
function bestLoss = saveData(slowFast,bestLoss,iteration,lossTrain,params)
if iteration >= params.SaveBestAfterIteration
    trainingLoss = extractdata(gather(lossTrain));
    if trainingLoss < bestLoss
        bestLoss = trainingLoss;
        slowFast = gatherFromGPUToSave(slowFast);
        data.BestLoss = bestLoss;
        data.slowFast = slowFast;
        data.Params = params;
        save(params.ModelFilename,'data');
    end
end
end
%[text] #### `gatherFromGPUToSave`
%[text] The `gatherFromGPUToSave` function gathers data from the GPU in order to save the model to disk.
function slowfast = gatherFromGPUToSave(slowfast)
if ~canUseGPU
    return;
end
slowfast.Learnables = gatherValues(slowfast.Learnables);
slowfast.State = gatherValues(slowfast.State);
    function tbl = gatherValues(tbl)
        for ii = 1:height(tbl)
            tbl.Value{ii} = gather(tbl.Value{ii});
        end
    end
end
%[text] #### `extractVideoScenes`
%[text] The `extractVideoScenes` function extracts training video data from a collection of videos and its corresponding collection of scene labels, by using the functions `sceneTimeRanges` and `writeVideoScenes`.
function extractVideoScenes(groundTruthFolder,trainingFolder,classes)
% If the video scenes are already extracted, no need to download
% the data set and extract video scenes.
if isfolder(trainingFolder)
    classFolders = fullfile(trainingFolder,string(classes));
    allClassFoldersFound = true;
    for ii = 1:numel(classFolders)
        if ~isfolder(classFolders(ii))
            allClassFoldersFound = false;
            break;
        end
    end
    if allClassFoldersFound
        return;
    end
end
if ~isfolder(groundTruthFolder)
    mkdir(groundTruthFolder);
end
downloadURL = "https://ssd.mathworks.com/supportfiles/vision/data/videoClipsAndSceneLabels.zip";

filename = fullfile(groundTruthFolder,"videoClipsAndSceneLabels.zip");
if ~exist(filename,'file')
    disp("Downloading the video clips and the corresponding scene labels to " + groundTruthFolder);
    websave(filename,downloadURL);    
end
% Unzip the contents to the download folder.
unzip(filename,groundTruthFolder);
labelDataFiles = dir(fullfile(groundTruthFolder,"*_labelData.mat"));
labelDataFiles = fullfile(groundTruthFolder,{labelDataFiles.name}');
numGtruth = numel(labelDataFiles);
% Load the label data information and create ground truth objects.
gTruth = groundTruth.empty(numGtruth,0);
for ii = 1:numGtruth
    ld = load(labelDataFiles{ii});
    videoFilename = fullfile(groundTruthFolder,ld.videoFilename);
    gds = groundTruthDataSource(videoFilename);
    gTruth(ii) = groundTruth(gds,ld.labelDefs,ld.labelData);
end
% Gather all the scene time ranges and the corresponding scene labels 
% using the sceneTimeRanges function.
[timeRanges, sceneLabels] = sceneTimeRanges(gTruth);
% Specify the subfolder names for each duration as the scene label names. 
foldernames = sceneLabels;
% Delete the folder if it already exists.
if isfolder(trainingFolder)
    rmdir(trainingFolder,'s');
end
% Video files are written to the folders specified by the folderNames input.
writeVideoScenes(gTruth,timeRanges,trainingFolder,foldernames);
end
%[text] #### `initializeTrainingProgressPlot`
%[text] The `initializeTrainingProgressPlot` function configures two plots for displaying the training loss, and the training accuracy.
function plotters = initializeTrainingProgressPlot(params)
if params.ProgressPlot
    % Plot the loss, training accuracy, and validation accuracy.
    figure
    
    % Loss plot
    subplot(2,1,1)
    plotters.LossPlotter = animatedline;
    xlabel("Iteration")
    ylabel("Loss")
    
    % Accuracy plot
    subplot(2,1,2)
    plotters.TrainAccPlotter = animatedline('Color','b');
    legend('Training Accuracy','Location','northwest');
    xlabel("Iteration")
    ylabel("Accuracy")
else
    plotters = [];
end
end
%[text] #### `updateProgressPlot`
%[text] The `updateProgressPlot` function updates the progress plot with loss and accuracy information during training.
function updateProgressPlot(params,plotters,epoch,iteration,start,lossTrain,accuracyTrain)
if params.ProgressPlot
    
    % Update the training progress.
    D = duration(0,0,toc(start),"Format","hh:mm:ss");
    title(plotters.LossPlotter.Parent,"Epoch: " + epoch + ", Elapsed: " + string(D));
    addpoints(plotters.LossPlotter,iteration,double(gather(extractdata(lossTrain))));
    addpoints(plotters.TrainAccPlotter,iteration,accuracyTrain);
    drawnow
end
end
%[text] #### `initializeVerboseOutput`
%[text] The `initializeVerboseOutput` function displays the column headings for the table of training values, which shows the epoch, mini-batch accuracy, and other training values.
function initializeVerboseOutput(params)
if params.Verbose
    disp(" ")
    if canUseGPU
        disp("Training on GPU.")
    else
        disp("Training on CPU.")
    end
    p = gcp('nocreate');
    if ~isempty(p)
        disp("Training on parallel cluster '" + p.Cluster.Profile + "'. ")
    end
    disp("NumIterations:" + string(params.NumIterations));
    disp("MiniBatchSize:" + string(params.MiniBatchSize));
    disp("Classes:" + join(string(params.Classes),","));
    disp("|===========================================================================================|")
    disp("| Epoch | Iteration | Time Elapsed | Mini-Batch | Mini-Batch |  Base Learning  | Train Time |")
    disp("|       |           |  (hh:mm:ss)  |  Accuracy  |    Loss    |      Rate       | (hh:mm:ss) |")
    disp("|===========================================================================================|")
end
end
%[text] #### `displayVerboseOutputEveryEpoch`
%[text] The `displayVerboseOutputEveryEpoch` function displays the verbose output of the training values, such as the epoch, mini-batch accuracy, and mini-batch loss.
function displayVerboseOutputEveryEpoch(params,start,learnRate,epoch,iteration,...
                accTrain,lossTrain,trainTime)
    if params.Verbose
        D = duration(0,0,toc(start),'Format','hh:mm:ss');
        trainTime = duration(0,0,trainTime,'Format','hh:mm:ss');
        
        lossTrain = gather(extractdata(lossTrain));
        lossTrain = compose('%.4f',lossTrain);

        accTrain = composePadAccuracy(accTrain);

        learnRate = compose('%.13f',learnRate);

        disp("| " + ...
            pad(string(epoch),5,'both') + " | " + ...
            pad(string(iteration),9,'both') + " | " + ...
            pad(string(D),12,'both') + " | " + ...
            pad(string(accTrain),10,'both') + " | " + ...
            pad(string(lossTrain),10,'both') + " | " + ...
            pad(string(learnRate),13,'both') + " | " + ...
            pad(string(trainTime),10,'both') + " |")
    end

    function acc = composePadAccuracy(acc)
        acc = compose('%.2f',acc*100) + "%";
        acc = pad(string(acc),6,'left');
    end

end
%[text] #### `endVerboseOutput`
%[text] The `endVerboseOutput` function displays the end of verbose output during training.
function endVerboseOutput(params)
if params.Verbose
    disp("|===========================================================================================|")
end
end
%[text] ## References
%[text] %[text:anchor:DDAF45F5] \[1\] Christoph Feichtenhofer, Haoqi Fan, Jitendra Malik, and Kaiming He. "SlowFast Networks for Video Recognition." *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (CVPR), 2019.
%[text] %[text:anchor:M_AE79BD07] \[2\] Will Kay, Joao Carreira, Karen Simonyan, Brian Zhang, Chloe Hillier, Sudheendra Vijayanarasimhan, Fabio Viola, Tim Green, Trevor Back, Paul Natsev, Mustafa Suleyman, Andrew Zisserman. "The Kinetics Human Action Video data set." *arXiv preprint arXiv:1705.06950*, 2017.
%[text] %[text:anchor:M_F7A14033] \[3\] Loshchilov, Ilya, and Frank Hutter. "SGDR: Stochastic Gradient Descent with Warm Restarts." *International Conferencee on Learning Representations 2017*. Toulon, France: ICLR, 2017.
%[text] *Copyright 2021-2023 The MathWorks, Inc.*

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline","rightPanelPercent":40}
%---
%[output:440a126d]
%   data: {"dataType":"matrix","outputData":{"columns":1,"header":"4×1 categorical array","name":"classes","rows":4,"type":"categorical","value":[["clapping"],["noAction"],["somethingElse"],["wavingHello"]]}}
%---
%[output:0d3b8a16]
%   data: {"dataType":"textualVariable","outputData":{"header":"categorical","name":"gestureLabel","value":"     wavingHello \n"}}
%---
%[output:5c468cac]
%   data: {"dataType":"textualVariable","outputData":{"header":"single","name":"score","value":"0.4753"}}
%---
%[output:4d600179]
%   data: {"dataType":"text","outputData":{"text":"[==================================================] 100%\nElapsed time: 00:00:33\nEstimated time remaining: 00:00:00\n","truncated":false}}
%---
%[output:99e916d3]
%   data: {"dataType":"textualVariable","outputData":{"name":"evalClipAccuracy","value":"0.9847"}}
%---
%[output:61399c46]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAA0gAAAH6CAYAAAA9emyMAAAQAElEQVR4AezdCcBU0\/\/H8e+07\/ueUtojUhFFQhH\/FNlCi12WkK3sO9kj+\/aTEEmLSEgqkkgS2rVpU2nf1\/98Dvdxn2mefeZ5ZnnTfWbm3nPPPed178zc75xzz81Xrly5\/UwYcAxwDHAMcAxwDHAMcAxwDHAMcAxwDJTbn8\/4D4GEFaBiCCCAAAIIIIAAAghkTYAAKWtepEYAAQRiQ4BSIIAAAggggEBUBAiQosJKpggggAACCCCQXQHWQwABBPJSgAApL\/XZNgIIIIAAAggggEAyCVDXOBAgQIqDnUQREUAAAQQQQAABBBBAIHcECJCy68x6CCCAAAIIIIAAAgggkHACBEgJt0upEAI5FyAHBBBAAAEEEEAgWQUIkJJ1z1NvBBBAIDkFqDUCCCCAAALpChAgpcvDQgQQQAABBBBAIF4EKCcCCERCgAApEorkgQACCCCAAAIIIIAAAtETyMWcCZByEZtNIYAAAggggAACCCCAQGwLECDF9v5JxNJRJwQQQAABBBBAAAEEYlaAAClmdw0FQwCB+BOgxAgggAACCCAQ7wIESPG+Byk\/AggggAACuSHANhBAAIEkESBASpIdTTURQAABBBBAAAEEwgswFwG\/AAGSX4PnCCCAAAIIIIAAAgggkNQCCRYgJfW+pPIIIIAAAggggAACCCCQQwECpBwCsjoCuSbAhhBAAAEEEEAAAQSiLkCAFHViNoAAAgggkJEAyxFAAAEEEIgVAQKkWNkTlAMBBBBAAAEEElGAOiGAQJwJECDF2Q6juAgggAACCCCAAAIIxIZAYpaCACkx9yu1QgABBBBAAAEEEEAAgWwIECBlAy0RV6FOCCCAAAIIIIAAAgggYEaAxFGAAAKJLkD9EEAAAQQQQACBTAsQIGWaioQIIIAAAgjEmgDlQQABBBCItAABUqRFyQ8BBBBAAAEEEEAg5wLkgEAeCRAg5RE8m0UAAQQQQAABBBBAAIHYE8iNACn2ak2JEEAAAQQQQAABBBBAAIEwAgRIYVCYhUDmBUiJAAIIIIAAAgggkEgCBEiJtDepCwIIIBBJAfJCAAEEEEAgCQUIkJJwp1NlBBBAAAEEkl2A+iOAAAJpCRAgpSXDfAQQQAABBBBAAAEE4k+AEudQgAAph4CsjgACCCCAAAIIIIAAAokjQIAUy\/uSsiGAAAIIIIAAAggggECuChAg5So3G0MAAU+ARwQQQAABBBBAIBYFCJBica9QprACVatWNSYMOAY4BuLgGOCzis9rjgGOgTw7BsKeRDEzSwIESFniInFeCeiE6P7XRtjw4cOZMOAY4BjgGOAY4BjIs2OA7+FYPxcZOHCgC87y6pwtEbZLgJQIezEJ6qAAqUn5\/TZgRj6747v8TBhk+xh4b+4\/H3v9+vWz7t27M2GQ7WNAJyH6+OVY4n2U088SjiWOoZweQ976OpZatGihjyam7Aj8u84\/Zwr\/vuABgVgX+PXvgDFhkJNj4LfgMaTj\/IcffjAmDHJ6DHAscQzl9Bjy1udY4ljyjoWcPupYYsqZAAFSzvxYOzYFKBUCCCCAAAIIIIAAAtkSIEDKFhsrIYAAAnklwHYRQAABBBBAIJoCBEjR1CVvBBBAAAEEEMi8ACkRQACBGBAgQIqBnUAREEAAAQQQQAABBBJbgNrFjwABUvzsK0qKAAIIIIAAAggggAACURYgQMoyMCsggAACCCCAAAIIIIBAogoQICXqnqVeCGRHgHUQQAABBBBAAIEkFyBASvIDgOojgAACySJAPRFAAAEEEMiMAAFSZpRIgwACCCCAAAIIxK4AJUMAgQgKECBFEJOsEEAAAQQQQAABBBBAIJICuZ8XAVLum7NFBBBAAAEEEEAAAQQQiFEBAqQY3TGJWCzqhAACCCCAAAIIIIBArAsQIMX6HqJ8CCAQDwKUEQEEEEAAAQQSRIAAKUF2JNVAAAEEEEAgOgLkigACCCSXAAFScu1vaosAAggggAACCCDgCfCIQBgBAqQwKMxCAAEEEEAAAQQQQACB5BRIlAApOfcetUYAAQQQQAABBBBAAIGIChAgRZSTzBCIhgB5IoAAAggggAACCOSWAAFSbkmzHQQQQACBAwWYgwACCCCAQIwJECDF2A6hOAgggAACCCCQGALUAgEE4lOAACk+9xulRgABBBBAAAEEEEAgrwQSersESAm9e6kcAggggAACCCCAAAIIZEWAACkrWomYljohgAACCCCAAAIIIIBAigABUgoFTxBAINEEqA8CCCCAAAIIIJBVAQKkrIqRHgEEEEAAgbwXoAQIIIAAAlESIECKEizZIoAAAggggAACCGRHgHUQyFsBAqS89WfrCCCAAAIIIIAAAgggEEMCUQ2QYqieFAUBBBBAAAEEEEAAAQQQyFCAAClDIhIgEFaAmQgggAACCCCAAAIJKECAlIA7lSohgAACORNgbQQQQAABBJJXgAApefc9NUcAAQQQQCD5BKgxAgggkIEAAVIGQCxGAAEEEEAAAQQQQCAeBChjZAQIkCLjSC4IIIAAAggggAACCCCQAAIESDG5EykUAggggAACCCCAAAII5IUAAVJeqLNNBJJZgLojgAACCCCAAAIxLECAFMM7h6IhgAACCMSXAKVFAAEEEIh\/AQKk+N+H1AABBBBAAAEEEIi2APkjkDQCBEhJs6upKAIIIIAAAggggAACCBwokHoOAVJqD14hgAACCCCAAAIIIIBAEgsQICXxzk\/EqlMnBBBAAAEEEEAAAQRyIkCAlBM91kUAAQRyT4AtIYAAAggggEAuCBAg5QJyZjdx3nnn2cSJE+2xxx7L7Cq5kq537942ZcqUmCtXrlQ+BjZSvFA++6hbdZt0VU07pmbRA0rU7chSNuP62jb35kMOmH67sbbd0LqsW+etc6sesDx0nU8vPsil5Q8CCCCQuwJsDQEEEIgdgXyxUxRKggAC4QTuObm8NapUONwiN696qYJWKL\/Z2q17be6aXammeWt32eote126pRt2p1rmpVWarbv2uTTbd+93j\/xBAAEEEEAAgQgJkE3cCRAgxd0uy\/0CDxw40I499ljr27dv7m88ibeolqNHTq1o\/9eghOUPpA1RpWR+CwQC9vn8rdbp7WWppi7vLLchv2xyK9\/z5dpUy7y0k5dst8IFArZq8x577rv1Li1\/EEAAAQQQQACBZBXIl6wVz0a9WQWBXBM4rlZRG3xeVetyWEnbsWe\/7d6bdsvOwWUK2q7g8hWb9mS5fO3rFbdOjUrY3mAD0rDfNtukRduynAcrIIAAAggggAACiSRAgJRLe7NAgQJ28cUX26hRo2zy5Mlu0vMePXqkWwJvvZEjR7rrk3QtkNYfM2aM3XzzzablXgaDBg2yL7\/80i677DIbPny428akSZPsgw8+sA4dOnjJ3KN3XZFahV566SWX93fffWfh8vXSetdG1a5d2z766CPT9jp27JiyLZVL29U8txHfn7Zt29qQIUNM5fHSdevWzeWjvJSnL3nSP738qDJ2aOXCpm5xr\/6wwQVA4VCaVClsZYrmt53BIGrZxt3hkqQ7r8uhJa1csfz2+1877c1pG9NNy0IEEEAAAQQQQCAZBAiQcmEvK4h5+OGH7corr7RixYrZ119\/7SY9VzBzxRVXpFmKO+64w7S8UKFCLogZNmyYTZ8+3eXTuXNnu\/TSS1OtW7hwYVPQVbBgQfv8889txowZVqVKFevXr5+de+65qdLqxamnnmqNGjWyadOm2dixYy1fvnx29tln20MPPaTF6U5Vq1a1Pn362ObNm23EiBH266+\/Wvny5d28Tp06payr\/O6++26rVq2azZo1y0aPHm379u1z9VL6lIQ8SRHYtmuffTpni\/UYutL+2rInZX7ok+qlCliJQvlcC9OVR5exmTf8M1jDz9fXslfOqmJ1yxcKXSXl9XmHl7QWBxWxzTv32YhZm827DiklAU8QSBQB6oEAAggggEAWBPJlIS1Jsylw+umnW8uWLW3VqlV27bXX2l133eWmJ554wnbt2mWnnHKKKdgIzb5+\/frWuHFj27hxo91zzz1ueuqpp0wtOoMHD7b9+\/e7fP3rKTBas2aNa1164IEH7Prrr7f\/\/e9\/LskZZ5xhpUuXds+9PwqIXnnllZT0t912m2n9Fi1a2EknneQlC\/tYokQJF1gpyHvyySetV69eroVIgd+RRx7p1tH2FMgpSHz11Vddmv79+9vll19uCxYsMAV0LiF\/UglcM+ovu+nT1e66oFQLQl7UCQZARQsGrELx\/FatVAHXRe7rhduCAZNZ20OK2dP\/VynNIOnkOsWtVOF89vtfO23ozM0hOfMSAQQQQCAeBCgjAghEXoAAKfKmB+SoAQ7UAjRhwgSbN29eyvLx48fbsmXLrHjx4takSZOU+d4Tpe3ataspwFILjzdfj7\/99psLrhR46LU3KeD65JNPUm1HrTsrVqywgw46yI4\/\/ngvqXucOXOm6\/rmXgT\/6LW68alMoWmDi1P927p1q2ul2rPnvxYOtRCpDAqSlFh5aLvLly83lUvzNG3YsMF1N9y5c6deMmVToEyRfG5NjUjX7YOVdt3Hf1mvEavsljH\/BFf1Kxayq48p49L4\/7SpXcwOq1LYtu3eZ1\/M3+pfxHMEEEAAAQQQQCAWBPKsDP+cXeXZ5pNjw+patnv3blMLkr\/GCiwuueQSFwB98cUX\/kWpnisIatasmWt9UauQWo\/UZU8tOKkSBl8oOJk9e3bw2X\/\/1AL1559\/WpEiRaxmzZr\/LQg+mz9\/fvBv6n8LFy50wVdo2tSpzFSn9etTj3q2d+9el0wtR3qiPLRdbV\/l0Dxv0rxt27Z5L3nMhsDDX\/9tTQYscqPTLfh7V0oOGmxhzNyttm\/ffmtcqbBpRLyUhcEnal0qVzS\/Ld+0x0bN2hKcwz8EEEAAAQQQQAABCeTTH6bYFdDgChrE4IUXXrCePXtau3btrHLlyrZkyRIL1\/qiVp21a9eGrVAgELD8+fOb95+CqbTSKo0CMz2mNW3fvt3UEhRuedGiRd1sbS8Q3K57EfJH6yqPkNm8jJCAAqade\/cHg6OAaTAHf7ZNqxY27ZaZK3dy7ZEfhucIIIAAAgggkPQCBEgxfAio1UjXEJUtW9a++uord\/1SmzZt3DVL7777rmvBCS2+usZVqFAhdLYLjNS6s2PHjpRl6vaXVlolikTwom3qWinlFzqpZalgwYKhs3mdRQENtBBuMAZdmxSwgO3fb7Yn2JLkZdv64KJWqUQBFxhNW\/bf8eAt5zFrAqRGAAEEEEAAgcQSyJdY1YnN2qhrnQIBjSYXWkINbqChuTXyXOiy5s2bW6lSpWzx4sV23333udHr1C1P6dR1TQGOnvsnzTv44IP9s9zADOrmp4Dnjz\/+SLVM1welmhF8ofWVj7YbfJmjf0uXLjUFZTVq1HDl8GdWr149Vz\/\/PJ5nTWB4t+r2zvnV7NIWqQffUC4KmnQD2JWb95g\/EGpU4jhOZAAAEABJREFUqbCVLJzPNu7YZ\/N93fK0DhMCCCDgE+ApAgggkJQCBEi5sNt13x91Z1Prj0am8zZ5+OGHm4IEXcujwQ28+d6j5qsFRsGV\/3qjWrVqufsaKYjRMu96H62neRq6u0yZMnrpJg3vrQBJwcpPP\/3k5nl\/NDiE7lHkvdboc61atXJd57799ltvdrYfv\/nmGzcQRfXq1c1\/fySVT6PbMYpdtmndijNX7XQtRGoV0sALbmbwj55rlLq9wZajKUu3B+f8969mmQKmwGn1lj32a3D9\/5bwDAEEEEAAgWQRoJ4IpC1AgJS2TcSWjBkzxqZOneruA6RhujVkt+4zpOde97nQUeq08YkTJ5quEVKLznPPPWe33HKLqcXptddeM90\/aMuWLW6Y7HLlyim5m9SdrUGDBvb666+7ex+9\/PLL1r17d9NgCBrcIXSgBLVQ3Xnnne6+RyrT448\/bgpexo0bZ5EIkLQ93fdI5dJ9oFQe3ZNJ5VM5Nd8VnD\/ZEnjn5002f+0uq1KygD1+WkV7vlNle61LFRvQsZJVLJHfpv65w17\/MfUNYCsWL2CB4NbUshR84B8CCCCAAAIIIICATyDuAyRfXWL2qbrFKQh58803XRnVwnPiiSe6oEWBggIltyDkz6JFi0z3DFK3OLUanX322da0aVMXbOmeQ7pfkVqPateunbKmBmnQfY90fyPd96hRo0bufkP33nuvTZgwISWd90TBi+5HpOG4M1Mmb72sPH744YeuHupqqPs6qVwq39tvv20qrwabWLduXVayJO2\/AhqI4coRq+zj2VssfyBg7eoVt+NrF7Ptu\/fboJ822vWj\/3LXGv2b3D3o2iQ92bZrvx6YEEAAAQQQQAABBHwCBEg+jGg+VZCkYEjBQevWrU2TupgpSPC2O3ToUDvhhBOsb9++3iz78ccfXQuQuufpfkoaxU43mlXQdOGFF7pR7XQ\/pZQVgk90j6QuXbq4bSg\/3chV+QQXHfBPLUtXX3212264MmmFgQMHmrbtlUuBm4I1TXquNN7k1UEj7nnz9Dh27Fg7\/\/zzTfXQdlQ+BWZapmuj1NKk50ypBNwLDcPdbOBia\/PKUvs+pLucEqzavMduHbPajnphsTV8aqGbWr+8xB6d8PcBwZHSX\/zhSmsQTHfnF2v0kgkBBBBAAAEEEEDAJ0CA5MPgaeQFWrRoYepiqECwatWqqTag4E03lJ0zZ06q+bxAAIFkEKCOCCCAAAIIxKYAAVJs7peEKZVuRLtixQqrW7euqSVK11\/169fPNEy5WsNWrlxpo0aNSpj6UhEEEEAAAQQMAgQQiGsBAqS43n2xX3h1nbv77rtN3QA1IESHDh1MXQsrV65sX3\/9tfXu3dvmzZtn\/IcAAggggAACCCAQ+wLJUEICpATay7rup3379m4Qh4yqpdYcXVekx4zS5nS5Wol03dQpp5xiGkJc21XrkeZpWU7zZ30EEEAAAQQQQAABBCIlQIAUKcm4y4cCI4AAAggggAACCCCAQKgAAVKoCK8RQCD+BagBAggggAACCCCQTQECpGzCsRoCCCCAAAJ5IcA2EUAAAQSiK0CAFF1fckcAAQQQQAABBBDInACpEIgJAQKkmNgNFAIBBBBAAAEEEEAAAQRiQSA6AVIs1IwyIIAAAggggAACCCCAAAJZFCBAyiIYyRFAAAEEEEAAAQQQQCBxBQiQEnffUjMEEEAgqwKkRwABBBBAIOkFCJCS\/hAAAAEEEEAAgWQQoI4IIIBA5gQIkDLnRCoEEEAAAQQQQAABBGJTgFJFVIAAKaKcZIYAAggggAACCCCAAALxLECAFFt7j9IggAACCCCAAAIIIIBAHgoQIOUhPptGILkEqC0CCCCAAAIIIBD7AgRIsb+PKCECCCCAQKwLUD4EEEAAgYQRIEBKmF1JRRBAAAEEEEAAgcgLkCMCySZAgJRse5z6IoAAAggggAACCCCAgATCTgRIYVmYiQACCCCAAAIIIIAAAskoQICUjHs9EetMnRBAAAEEEEAAAQQQiIAAAVIEEMkCAQQQiKYAeSOAAAIIIIBA7gkQIOWeNVtCAAEEEEAAgdQCvEIAAQRiToAAKeZ2CQVCAAEEEEAAAQQQiH8BahCvAgRI8brnKDcCCCCAAAIIIIAAAghEXIAAKROkJEEAAQQQQAABBBBAAIHkECBASo79TC0RSEuA+QgggAACCCCAAAI+AQIkHwZPEUAAAQQSSYC6IIAAAgggkHUBAqSsm7EGAggggAACCCCQtwJsHQEEoiZAgBQ1WjJGAAEEEEAAAQQQQACBrArkdXoCpLzeA2wfAQQQQAABBBBAAAEEYkaAAClmdkUiFoQ6IYAAAggggAACCCAQXwIESPG1vygtAgjEigDlQAABBBBAAIGEFCBASsjdSqUQQAABBBDIvgBrIoAAAsksQICUzHufuiOAAAIIIIAAAsklQG0RyFCAAClDIhIggAACCCCAAAIIIIBAsgjEb4CULHuIeiKAAAIIIIAAAggggECuCRAg5Ro1G0Ig8wKkRAABBBBAAAEEEMgbAQKkvHFnqwgggECyClBvBBBAAAEEYlqAACmmdw+FQwABBBBAAIH4EaCkCCCQCAIESImwF6kDAggggAACCCCAAALRFEiivAmQkmhnJ0JVKxc1q1RsPxMG2T4GvPdB9erVjQmDnBwDHEscPzk5fvzrcixxLPmPh5w8944lHnMmQICUM794XDuuy\/xIq732xslMGGT\/GNAxpDfB4MGDbfz48UwYZPsY0DHEscR7KBKfIxxLHEeROI6Uh3cs6bOJKfsCBEjZt2PNPBDo16+fde\/enQmDNI6BjI+NgQMHuiP38bF\/2E1DZzFhkO1jYNB3y9yxxOdSxu87PrfTN\/I+lziW0nfiOMrYxzuW3IcTf7ItQICUbTpWzAuBH374wZgwyOkxoGP3lz83GRMGOToGlm3SoZR7n0l8\/iW0tQ6mnH62sT7fjzoGdCwx5UyAAClnfqyNAAIIIIAAAgggkEMBVkcglgQIkGJpb1AWBBBAAAEEEEAAAQQQyFOBCAdIeVoXNo4AAggggAACCCCAAAII5EiAAClHfKycVAJUFgEEEEAAAQQQQCDhBQiQEn4XU0EEEEAgYwFSIIAAAggggMA\/AgRI\/zjwFwEEEEAAAQQSU4BaIYAAAlkSIEDKEheJEUAAAQQQQAABBBCIFQHKEQ0BAqRoqJInAggggAACCCCAAAIIxKUAAVKM7DaKgQACCCCAAAIIIIAAAnkvQICU9\/uAEiCQ6ALUDwEEEEAAAQQQiBsBAqS42VUUFAEEEEAg9gQoEQIIIIBAogkQICXaHqU+CCCAAAIIIIBAJATIA4EkFSBAStIdT7URQAABBBBAAAEEEEhWgfTqTYCUng7LEEAAAQQQQAABBBBAIKkECJCSancnYmWpEwIIIIAAAggggAACkRMgQIqcJTkhgAACkRUgNwQQQAABBBDIdQECpFwnZ4MIIIAAAggggAACCCAQqwIESLG6ZygXAggggAACCCCAQDwKUOY4FyBAivMdSPERQAABBBBAAAEEEEAgcgIESOlZsgwBBBBAAAEEEEAAAQSSSoAAKal2N5VF4D8BniGAAAIIIIAAAggcKECAdKAJcxBAAAEE4luA0iOAAAIIIJBtAQKkbNOxIgIIIIAAAgggkNsCbA8BBKItQIAUbWHyRwABBBBAAAEEEEAAgYwFYiQFAVKM7AiKgQACCCCAAAIIIIAAAnkvQICU9\/sgEUtAnRBAAAEEEEAAAQQQiEsBAqS43G0UGgEE8k6ALSOAAAIIIIBAIgsQICXy3qVuCCCAAAIIZEWAtAgggAACRoDEQYAAAggggAACCCCQ8AJUEIHMChAgZVaKdAgggAACCCCAAAIIIJDwAnEYICX8PqGCCCCAAAIIIIAAAgggkEcCBEh5BM9mEQgrwEwEEEAAAQQQQACBPBUgQMpTfjaOAAIIJI8ANUUAAQQQQCAeBAiQ4mEvUUYEEEAAAQQQiGUByoYAAgkkQICUQDuTqiCAAAIIIIAAAgggEFmB5MuNACn59jk1RgABBBBAAAEEEEAAgTQECJDSgEnE2dQJAQQQQAABBBBAAAEE0hcgQErfh6UIIBAfApQSAQQQQAABBBCIiAABUkQYyQQBBBBAAIFoCZAvAggggEBuChAg5aY220IAAQQQQAABBBD4T4BnCMSgAAFSDO4UioQAAggggAACCCCAAAJ5IxCpAClvSs9W7aKLLrIJEya4Sc9zSlK1alV74IEH7KyzzkrJqnfv3jZlyhR77LHHUubxBAEE4lvghEOr2ad3\/J8teqm7\/flKD5vz3IX21nUnWb2qpQ+oWNWyxezZS4+z357paktf7mGLg+tMeaSLXdGu8QFpmYEAAggggEC8CxAgxfkebNmypQUCAStQoIC1adPGPeakSjfeeKOdcMIJVrBgwZxkk2DrUh0EEkuge5v69uLlbaxJzfK2ZM1mGz1tsa1ct9VOOuwgeyE43x8klShS0J7q2drOOvoQ27Zzj33y02L7edFaq1K2uN10xhF28YkNEwuH2iCAAAIIJL0AAVIcHwItWrSwunXr2qpVq9xUo0YNa9q0acRrNHDgQDv22GOtb9++Ec+bDBFAIHcFFPB0Pa6elSxayL6ds9I6PvKpXfPaJDuj\/xj3ukH1MnZ7l+YphVIQdGz9yjZn+Xq76NkvXdqzHv\/MRv+4yIoVLmDnt65ryjNlBZ4ggAACCCAQ5wL54rz8SV18BUilSpWyefPm2a+\/\/mplypSxE088MalNqDwCCKQv0O7wg6x2pZK2bssOe2fSPNuyY7dbQY\/vfTPPNm3bFWxZKmetG1Zxgc8JjavZzj377J3gsvkrN7q0+qNWp3VbdlqFkkWseZ2KmsWEQMwJUCAEEEAgOwIESNlRy8Q6um5n4sSJ1qNHD3ftzoQJE9x1PHrUtTy61sefjYKbu+66y7744gv77rvvbPLkyTZq1Ci7+OKLw3abK126tLVq1cr27t3rgqOffvrJduzYYUcffbSF5u1t5\/jjj7c33njDVC5dUzRu3Dh78MEHXWBVu3Zt++ijj1w3vUKFClmfPn3syy+\/NHXhU12UXuX28tJju3bt7N13303Jb0Kwjmptql+\/vhanTIMGDXJ5d+zY0QYPHmyTJk1ydRwzZoxdfvnlYeuXsjJPEEAgogJ1q5S2IgULBAOknTZm+pJUeU\/4fYWt3bzDSgVbl+pVLWNtD61mlUoXtTUbt9u3s1emSvvlzGV25C1D7ai+w2xicL1UC3mBAAIIIBBtAfKPogABUhRxlXXXrl2tWbNm9u2339pnn31mmzdvdkHIPffckxIYKDh66qmn7PTTT7dNmzbZ2LFj7euvv7ZixYrZpZdeavfee29KWuWpqXnz5latWjVbvXq1ffPNNzZt2jRbs2aNVapUyRQIKY1\/uuCCC1wwpC55s2fPdsHXhg0b7OSTT7ZHHnnE1q9fbzJel8sAABAASURBVApY5s+fb7t27XJBzIgRI2zp0qUW7j\/lp4CuevXqNnPmTBcALVmyxNX1ySeftNatW6daTS1dN9xwgxUtWtRtRwGX6qcAUnVMlZgXCCCQpwIF8+dzLUM1KpSwIoUK2Ir1W+3C4+rZ9CfOTRmkYeIDZ1rX1nXztJxsHAEEEEAAgWgIECBFQ\/XfPNUSo6cPP\/ywKZjQ6HD333+\/C0YOPvhga9KkiVkwwRVXXGGNGjUyBS5qUVE6pb\/ttttMQYxaihQ8BZOm\/FNLUfHixW3OnDm2cuVK03VIP\/\/8s2mbul4oJWHwiVqUunTp4gZzePXVV61Xr17Wv39\/13qzaNEia9y4sQva1LqkvIKrmFqkXnzxRZe3XvsntRApQNK8V155xdTCpKDosssuc0FghQoVrFu3bqmCuhIlSrhgS\/XTtm+++WZ7\/\/33LV++fC6oUl5MCCAQfYE\/\/95iu\/bus5JFC7pudP4t6lqjMsULp8wqXrig5Q8ErNFBZe2ydo1t0\/bdNurHRTZr2XqrWbGk3XveUdb7tCYp6XmCAAIIIIBAIghkKkA6\/PDD3QmvunVZ8L8CBQq4k2J10VJXsOHDh5u6TwUX8S9EYMGCBaauZ97sGTNm2Nq1a90ocQpmqlSpYrqWaOvWra672oZgq46XVgGPutuppcUf9CjgUQvSzp077ccff\/SS2w8\/\/GBbtmyxBg0auDy9BQqw1LK0cOFC++CDD7zZLviaOnWqC5wUoKUsyOCJRrkrV66cazkaMmRISuo9e\/a4liTVT132\/ANGqFVKLV3++um6KXULVKtSSiY8SSgBKhN7Aj8uWG2rNmyziqWK2jnH1klVwDNa1LJyJf4LkLyFZYoVtilzV1nHRz613m98Y6c\/\/ImN\/GGhFS1UwM4O5nFI5VJeUh4RQAABBBCIe4F8GdVAgY+6f51zzjmmlgGl7xJsjdBrtWCoBUAn7Lfccoude+65WszkE\/j77799r8wUROzfv9\/y589vFStWtIMOOsgUeCpAUhe1VImDLxTUKLhQd7rgS\/fvqKOOcuuqS50\/QFKrj1qAypQp465PcomDf7SugjF1x9P2g7NS\/j333HOmgCf0+qKUBGGeHHLIIa78ixcvPmCpWsHUXU9Bj9J5CXStlAIn77UeVRZZFClSxBQoah4TAghEV2DhX5vsjXGzbOuO3XZ2yzr29X2d7cUr2rjHM46qbRu37TqgAJu277Kh3y1IGdBBCQZPnGcr12+zqmWKWZvG1TQr2SbqiwACCCCQoAKZCpAUCKkL17Zt2xzDSSed5LpyzZo1y9TVauTIka6rlC7aLxBsXXKJ+OME1q1b5x5D\/yhAUsuQHjUpgNi3b19osrCvNVJd4cKFXXCl1jtdz6NJ1y7Vq1fPtQipVUqBV9gMcjhTQbGy2L37n9Gv9DyjSfVTQBcunY4ZBVThljEPAQQiLzB40jx7cNg0W7R6k9UOtv50bF7Ldbl7YuTPNnvZetsf\/H+P7\/No+649tmbT9lQFmb5wjWm+d71SqoW8QACBOBeg+Agkt0C6AVKdOnXcL\/vLly83XTuj1gl1xVKLhFo1Pv\/8c1u8eLG9\/PLLtmzZMjd6mk7Qk5s0a7VX4KBJQZIXeKSXg67\/0X5R9zoNqKAg1T\/pmiQFsjVr1nQtQ+nlld1lXiBXsGDB7GbBegggkMcC709eYCfcM9JqXT3YavZ621r0HWZjZyy1amWLuxvCLli50bzrlfK4qGweAQQQQACByAlkIqd0AyR1qVPrkU64FRwpPw0soJaJjRs3mq4h0Tw9V2uCWgE0WpnmMWVOQIGl\/OSm4DN0LXVTU\/e4FStWuEW6nkj+eq3BETQwgn\/SgA+67kktTGpp0kp\/\/fWXG5lO1yGptUbzvEktgF999ZU9\/fTT3qwMH9XtT0GdgrXQxKpD2bJlbfv27aZ0oct5jQACeStwdL1K9u1DZ9nPT55n7Q8\/KFVhjmtU1SqWLmqrN243Dfk9Z\/kGW7\/lv2G\/\/Yl1n6SSRQvazj17bcnazf5FPEcAAQQQQCCuBdINkMLVTCfA3gm7rjdRGp10BwIBd08enThrHlPmBNR1UUN0FylSxM466yzT9UPemkceeaS7lkitRVOmTHGjwmmwhoLBlhsN4KDAykvrPeq6Ht1nSOuopUlBjAZH0PVHtWvXTnWdmPab8lMwpZvNennoUS1aegw3TZw40dR1sGHDhq6LpZdG+Z199tnuWrUlS5bYjBkzvEXReCRPBBDIhsAP81fbpu27rWzxwnbCodVTcqhXtbSdd2wdK1wgn02ctcJdb\/TL4rX286K1bjAGDfOtNN4KGuChYqmipmuaPpu+1JvNIwIIIIAAAnEvkG6ApFYjnYSXKVPGNJKdBmM47LDDbP\/+\/aZuXV7tdU2SlimtWkS8+TxmTuC1115zQ3wr+Hz99ddN90h66KGH7PHHH7fy5cvb999\/7+4dpFHhatSoYWrR04AMaeWugRt0PyWNNKd9o\/2oa5WU\/qqrrjINutGvXz83zLauVZo7d657ruUaYEEB8BlnnGHXXHON6zap+f5JwZQ3ep3y081hNUiHhgk\/7bTTTCPVabmCNf96PEcAgcwKRDfdkG\/muUEadB+jD28+1Q3S8M4N7azJweVtyry\/7OnRv6QU4JlPfrE5y9dbw+plTWk0oMOYOzvamUcf4vJ4\/9v5LphKWYEnCCCAAAIIxLlAugGSbhL6+++\/uxHTdLKuE2DdGFQnwLrxqYIi3dPmjjvuMHXFU6uGWkTi3CTXiy9P3RdIXd3U1a5Dhw7uvkQa2U7Bk+6JpGBDXeYUrP7555\/uRq5pFVQBzC+\/\/OJGmvO65Clgufvuu929iBQUde7c2bVWaZvatsqg\/BRI6dom3afp\/PPPdy1Ymh86KT\/te+1vBc9qOdKxMX36dLvxxhtTDW0eui6vEUAgbwUGT5pn\/Uf+bH9t3GZH1a1kGqRB9zwaPnWhXfnyhFQBz\/yVG+3a1yfZ+N+WWelihU1Dgeu+SAtWbrC73\/\/BlFfe1oatx50ABUYAAQRiXCDdAEllf+aZZ9xNQ0uWLGnetSU6idaJsEZhUzcrdflSi4YGa9A6TGZqVVH3NT2GevTs2dMNoDB06NCURQpQFMCccsopLihp06aNnXnmmfbWW2+5ocEt+N8TTzzhll1yySUp84Kzw\/5TXtp+jx49TC17SqSudnqtYb21TKMOKp22reWaFFwpTevWrV0ZP\/roo5S69O3bV0lSJo2a17VrV5fOy0\/XRSmPlETBJ6pv+\/btTfdcCr5M+afXmq\/gatGiRSnzeYIAAtEXGDxxrrW+c0TKIA2H9Xnf+vxvcqrgyCuFgqSLnx9vDa9\/z2pc9bbVvnqwtX9gtA0PBlReGh4RQAABBMwwSAyBDAMknTzrpLdbt26mR53MqhuYqq\/rTEaPHm19gyfOWrZhwwbNZkIAAQQQQAABBBBAAAEE4lIgwwDJq5V+4ddgAv4gSN2+1O1O3e28dInxSC0QQAABBBBAAAEEEEAgGQUyFSDpGhO1IGl4aSEVKFDAtSaNGzfOJk+ebOpy17FjRy1iQgCBWBegfAgggAACCCCAAAJpCmQYICnw0ahn55xzjhu+WTl16dLF9FoDM+jmphqsQaOYnXvuuVrMhAACCCCAQJ4IsFEEEEAAAQRyKpCpAEmBkEYr0\/DS2qCGjtZQ0BrqWzcaHTlypClQ0kX\/al1SGiYEEEAAAQQQQACBiAmQEQII5JJAugFSnTp1rEqVKrZ8+XK7\/\/77TffT0b16qlWrZrt27bLPP\/\/cFi9ebBq9Tvc\/UktSvXr1cqnobAYBBBBAAAEEEEAAAQTiXyC2apBugFShQgV3fyO1HCk4UtGbNGliuhZJQ0f\/+uuvmmV6vnv3bitatKjpPj5uJn8QQAABBBBAAAEEEEAAgTgTSDdAClcXtSCpe92KFSts9uzZLom61QUCAdu7d6+b3Ez+JKUAlUYAAQQQQAABBBBAIJ4F0g2Q1Gqk1qEyZcqYRrJTF7rDDjvM9u\/fb7r+yKu4rknSMqVVVztvPo8IIIBAAglQFQQQQAABBBBIAoF0A6SlS5fa77\/\/bhUrVrTHH3\/cdM+j6tWr24YNG0z3PlJQ1L9\/f7vjjjtcV7yff\/7ZNJhDErhRRQQQQAABBBJIgKoggAACCHgC6QZISvTMM8\/YTz\/9ZCVLlrSyZcva9u3b3X2Ppk+fbsWKFbOGDRtawYIFXRoN1qB1mBBAAAEEEEAAAQQQiAkBCoFAFgUyDJDUWtS7d2\/r1q2b6fHss8+2119\/3W1myZIlNnr0aOvbt69btiHYsuQW8AcBBBBAAAEEEEAAAQQQiEOBDAMkr06LFi2yadOmue513rw9e\/a4bnfqbufNi+IjWSOAAAIIIIAAAggggAACURXIdICUVimqVKliLVu2tLZt29pNN91k6nKXVlrmI4BAWgLMRwABBBBAAAEEEIgFgQwDJI1gN3DgQJs0aZJNmTLlgGnEiBE2YMAAe\/TRR+20005z90iKhYpRBgQQQACBGBGgGAgggAACCMSRQIYBUp8+fax58+aWP39+0w1j9+3bZ7t27bKtW7eabg7r1XX58uX2\/fffm0a+8+bxiAACCCCAAAIIJLIAdUMAgcQTSDdAqlmzph166KFu5Lqnn37aLr\/8cjeMt4by1qANuv+Rhv9eu3atkxk8eLDp3knuBX8QQAABBBBAAAEEEEAgXgWSttzpBki6z1Hp0qVNrUOjRo0yDdSg5+XLl7c6deqYBmlQF7vXXnvNDQHevXv3pIWk4ggggAACCCCAAAIIIBD\/AvkyU4X9+\/e7YEhpV6xY4e57pNYlvdY0ZswYF0Q1atTI\/PO1jCkGBCgCAggggAACCCCAAAIIZEog3QBJ1xrpOqNAIGAFChRwGf7999\/ueiS1LrkZwT9qSVIQpdYm\/\/zgIv4hgAACURUgcwQQQAABBBBAIJIC6QZICxcuNF1fVKlSJTvuuOPcdnWNkQKnBg0apARNCoqKFSvmlvMHAQQQQAABBCIiQCYIIIAAAnkgkG6AtHHjRvv2229Nwc\/9999vzz33nBulTq1I6k6nARo6depkDz30kFWvXt3WrVtnS5YsyYNqsEkEEEAAAQQQQACB+BGgpAjErkC6AZKK\/eabb9rEiRMtEAi464s0vPfw4cNNw30fe+yxdvvtt1vjxo3dkN\/jxo1zo9xpPSYEEEAAAQQQQAABBBBAIN4EMgyQdH3R3Xffbdddd50NGzbMdbkbMmSIPfnkkzZ\/\/nzbsmWLazV64oknTKPZxRsA5UUAAQQQQAABBBBAAAEEPIEMAyQv4cyZM+2dd94xdbvTvE8++cR69Ohh7du3t65du5peaz4TAgkkQFUQQAABBBBAAAEEkkwgn7++utaoWbNm1rJly2xNWld5+PPkOQIIIIBALApQJgQQQAABBBAIJ5AqQGrSpIk99thjNmDAgGxNWld5hNsQ8xBAAAEEEEAAgVwRYCPQV5AUAAAQAElEQVQIIIBADgRSBUi655EGYdB1RdmZtK7yyEF5WBUBBBBAAAEEEEAAAQTSEGB29AVSBUjTp0+3M888011XpGuLsjppXeUR\/WKzBQQQQAABBBBAAAEEEEAg8gKpAqTIZ0+OaQuwBAEEEEAAAQQQQAABBGJNIN0A6bjjjrMLLrggbJkffvhhd73S4YcfHnY5MxFAIIkFqDoCCCCAAAIIIBCnAmEDpKpVq9rzzz\/vAiB1m6tSpUqq6tWsWdMaNGhgbdq0sYEDB9pDDz1kjF6XiogXCCCAAAIJKkC1EEAAAQQSW+CAAKlMmTIu4GnevLmruQZeKFWqlHvu\/dm0aZONHz\/eli1bZgUKFLCTTjrJ7r33XvfcS8MjAggggAACCCCAQFwJUFgEEAgKHBAgnXfeeVavXj1bv369Pfroo3bppZfavHnzgkn\/+7dhwwZ78cUX7dxzz3UtTQqidO+kbt26\/ZeIZwgggAACCCCAAAIIIIBATAhkvhCpAqTSpUubrjvav3+\/vfXWW\/bJJ59kmNOQIUPs3XffdelOOOEEWpGcBH8QQAABBBBAAAEEEEAgHgVSBUiHHHKIVahQwZYvX26ff\/55puujtGvWrLHy5cu71qdMr0hCBLIhwCoIIIAAAggggAACCERLIFWAVKhQIStYsKDpZq8bN27M9DZXrlxp27Zts6JFi1ro9UqZzoSECCCAAAIIIIAAAggggEAeC6QKkPbu3Wua8rhMbB4BBBBAAAEEEk6ACiGAAALxIZAqQFq9erVt2bLFypYta\/Xr1890DZRW62h0O+WR6RVJiAACCCCAAAIIIIBAvAtQ\/oQSyOevzdKlS+2PP\/6wcuXKWceOHf2L0n3eqVMnt46uQ1q0aFG6aVmIAAIIIIAAAggggAACCMSqQKoASYX86quvbPv27fZ\/\/\/d\/dtFFF2lWupPSnHbaaa5rnu6NlG7i2F9ICRFAAAEEEEAAAQQQQCCJBQ4IkL744gsbO3asG6zhmmuucUN49+rVy4444gg3hHexYsWsWbNmpnkffvihKY0GZ\/j+++9t+PDhSUxJ1XNDoHr16saUXQPW07HjHaeVSxe2KqWYMMj+MeAdSzqumPh8yckxwLHE8ZOT48e\/rncs8ZgzgQMCJGX37LPP2meffWZ79uwxDf3ds2dPe\/nll+2bb74xtTC98MILpnkHHXSQSzN69Gi788473XOtz4RAtAQGDx5saqlkGo\/D+OwZ6BjS8fn0eY3t3SuOZEoUgzyoh44hHUs6pvhMyt77Ebd\/3HQMcSz9Y8ExkTMH71jS8cSUfYGwAZICo0cffdR69+5tahnavHmz6eax3mb27dtn69evt4kTJ9oVV1xhSqt1vOU8IhAtgX79+ln37t2ZMMj2MTBw4EB3eA4dcJ+9fMdVTBhk+xj48r1X3bH05MQ1dssnK5gwyPYxMPin9e5YGvLMffZCvysPmJiHSWaPgc\/ffcUdS\/zJmUDYAMnLcubMmdanTx875ZRTrFWrVnbhhRfaWWedZa1bt7bTTz\/ddLI6b948LzmPCERd4IcffjAmDHJ6DOhA\/ePXn2whEwY5OAb++O0nHUr2y8rtNnPlDiYMsn0M6BjSwaTPJaafDIPsGywIfqbpWIqjKSaLmm6AFFpijVC3atWq0Nm8RgABBBBAAAEEEEAAAQQSQiBLAVJC1JhKREeAXBFAAAEEEEAAAQQQSAABAqQE2IlUAQEEoitA7ggggAACCCCQPAIESMmzr6kpAggggAACoQK8RgABBBAIESBACgHhJQIIIIAAAggggEAiCFAHBLInQICUPTfWQgABBBBAAAEEEEAAgQQUiIsAKQHdqRICCCCAAAIIIIAAAgjEoECmA6RixYrZRRddZM8\/\/7wNGzbMRo4cac2aNbMqVarYNddcY7Vq1YrB6lEkBGJegAIigAACCCCAAAIIxJBApgKkDh062JAhQ+y6666z5s2bW\/Xq1a148eJWsGBBq1q1qnXs2NGefPJJq1+\/fgxVjaIggAACCOStAFtHAAEEEEAg\/gQyDJDatm1r119\/vVWsWNGWL19un332ma1cuTKlphs2bLD169e7oKl79+4p83mCAAIIIIAAAggkrAAVQwCBhBVIN0AqUKCAXXDBBVaiRAkbPny4de3a1R544AHbvHlzCsiiRYvsmWeecUFSo0aNrGbNminLeIIAAggggAACCCCAAALxJZDspU03QGrSpInVqFHDtRy9\/vrrtmfPnrBe06ZNszVr1ljp0qVdl7uwiZiJAAIIIIAAAggggAACCMS4QLoBUqFChdx1Rrt27TJ1pYvxulC8AwSYgQACCCCAAAIIIIAAAlkRSDdA2rRpk23fvt00gp0GY0grY41kV6RIEZdW66SVjvkIIIBAxATICAEEEEAAAQQQiIJAugHS\/Pnz3YAMGrXupptucoFSuDJo+G8FUBq8QeuES8M8BBBAAAEEEMicAKkQQAABBPJOIN0ASdccffrpp65lqHXr1m6o73vuucdKlixpgUDANCjDSy+9ZJ06dbJ9+\/bZuHHj0rxOKe+qyJYRQAABBBBAAAEEYkSAYiAQ8wLpBkgq\/ccff2waoGHr1q1WqVIlO+2009xADLoP0lVXXWVNmza1\/fv329ChQ+3DDz\/UKkwIIIAAAggggAACCCCAQFwKZBggqVa6SWyPHj1s2LBhpi50GzdutC1bttjixYtt1KhRdvHFF9uLL76opEwIIIAAAggggAACCCCAQNwKZCpAUu10fdFTTz1lCpQ6dOhg7du3d\/dI6t+\/vwuUlIYJgUQRoB4IIIAAAggggAACySmQ6QApOXmoNQIIIJBwAlQIAQQQQAABBNIRSDdAatasmY0cOdK+\/PLLTE1Kq3XS2R6LEEAAAQQQQACBKAmQLQIIIJBzgXQDpIIFC5oGYyhRooSlNylNvnzpZmX8hwACCCCAAAIIIIAAAtkUYLVcE0g3qpk6daq71ujYY4+10Onkk0+2a6+91gYPHmwbNmyw9evX22233WbTp0\/PtcKzIQQQQAABBBBAAAEEEEAgkgLpBkjpbWjbtm0uGNLodQMGDLDSpUvb1Vdfnd4qLPtHgL8IIIAAAggggAACCCAQowLZDpD89Rk\/frxplLs6deq4m8f6l\/EcAQSSSYC6IoAAAggggAAC8S0QkQBpz5497maxRYsWtVKlSsW3CKVHAAEEEEAgnADzEEAAAQSSQiAiAVLbtm2tcuXKtn37dtu0aVNSwFFJBBBAAAEEEEAgUQSoBwII\/CeQboDUsGFDGzhwoL3xxhtpThqk4f7773fXIP3xxx82e\/bs\/3LnGQIIIIAAAggggAACCCCQdwJZ3nK6AZIGXlCQ1LhxY0trqlu3rmk48Pnz59tLL72U5QKwAgIIIIAAAggggAACCCAQKwLpBkhLly61ESNG2LBhw9Kc3nvvPevTp49deumlNm\/evFipF+VIRAHqhAACCCCAAAIIIIBAlAXSDZA0Mt2sWbPso48+sqeeeirspC54ul+SBmqIclnJHgEEEEhYASqGAAIIIIAAArEhkG6AVLt2bevdu7cLjPQ8NopMKRBAAAEEEEAgjgQoKgIIIBBXAukGSJUqVXLDdm\/ZssUWLVoUVxWjsAgggAACCCCAAAIIRFeA3BNRIN0ASdcgbdiwwUqWLGn169dPxPpTJwQQQAABBBBAAAEEEEAgRSDdAEnXIL3\/\/vsuQNI1SP369TPd86hly5YWbmrWrJkVK1YsJfN4ekJZEUAAAQQQQAABBBBAAIF0AyQFQb169bISJUpYhQoVrHPnzvboo4\/agAEDwk6PPfaYNWnSBFUEEIgtAUqDAAIIIIAAAgggkEmBdAOk3bt329atW03XIGVmUlqtk8ltkwwBBBBAAIEcCrA6AggggAACkRVIFSCpe5y6yR1xxBFWoEABmz59up155pnWvn37TE1Kq3UiW0RyQwABBBBAAAEEklCAKiOAQJ4IpAqQ1D1O3eTuueceq1GjRp4UiI0igAACCCCAAAIIIIBAYgvEcu1SBUixXFDKhgACCCCAAAIIIIAAAghEW4AAKdrCCZ8\/FUQAAQQQQAABBBBAIHEECJAitC+rVq1qDzzwgJ111lkpOfbu3dumTJliekyZmcaT8847zyZOnGiDBg1KI0XkZqsbpcqV0fTll1+64dy1Za98WlevmRBICoEkq+T\/dbvS3p+xykbO3XTANOy3tXbhDXcmmQjVTU\/gjKZVbcb9J9u7Vx6VXjK7+sRDbM4j7e2xcw8Lm+78ow+y8bcdbwseO9UWP9HBZgfTvhPM88iDy4RNz8zkFrjnlaE29OcVdtKZFyQ3BLWPqgABUoR4b7zxRjvhhBOsYMGCEcox+tmsWbPGZs2aleY0Z84c27hxY\/QLwhYQQCAmBCpVP9gKFipk69f+ZYvn\/pZqWjJvlq1b\/VdMlJNCREYgJ7nUq1zCrj3pECtTrGC62bRtWNF6tK5pRQrmD5vuomNr2J0dG1jN8sVszsrN9skvK23D1t3Wum55e\/TsQ03bCbsiM5NSoMdN91rT1idaIBBIyvpT6dwTCBsgVatWzd577z3X+pFRK4N\/ub\/FIfeqkBhbGjp0qAuwevbsmWsVmj17tl122WVpTmr5UpCUawViQwggkKcC5atUs3yBfDbl81F2Y6dWqaabu7SxsUNez9PysfHYEFDLzpPnN7EGVUqmW6D2h1ay+zo3sqqli6SZ7oKWNaxEkQL2yYyV1nHAd3bdO79Yj9en2fzVW6x+lRLWvVXNNNdlQXIJdO9zj53Ro5cVKpz28eQT4SkCORLIl6O1WRkBBBBAIGEEqh5c13bv2mlrVixLmDpRkcgKXH3iIfb6xc3s8INK2\/ptu8JmXrxwAbvvzEb2dNfDrUa5osF0u8OmO7p2WStfopBt37XXJs1bm5Jm\/l9b7OclG4LBesDqVCyeMp8nySnQsOlR9tCgj+2cq\/pYvnz5bMf2bckJQa1zVSBsgLRixQq78MIL7dhjj83SpPslTZ06NcsVqF+\/vg0cONAmTJjgWq0mTZpkI0eOtB49ehyQV7t27ezdd9911+uo9UrraF3l4U88aNAg++ijj0zXznzwwQemPCdPnmzDhw+3Dh062GGHHWZvvPGGy+e7776zUaNGpbp+SHnpXlAXX3yxW6Z1lW7MmDF28803u\/tEKU3t2rXddtq0aWOFChWyPn36WGhLWuHChU3X7qisXpn1WtctKQ9NKudE3zVIXr6qR8eOHV25VQZNqoPmaT3\/1LZtWxsyZEiqunbr1s2VTxbK058+p89V\/oceesjGjRvn9pvKFurjbUP7R\/vJM1Bd5X\/UUen3XffW5xEBBKIrUK9JMytZpqzt2rnDVi9bEt2NkXtcCrSqW956tq5p6lY3ce4aGz97Tdh6nHpYJTu3RXUrUjCfffTTcpu9YlPYdL+v2Gybd+yxQgXyWa0KqQOhiiULu3XSCsLcQv4khcAp511sTVudaJs3rLcP9plhtgAAEABJREFUXnrCtm7akBT1ppJ5KxA2QMrNIumk\/ZFHHrHDDz\/c1J1r2LBh9uOPP1qZMmXs0ksvNQUoXnkuuOACu+uuu6x69eo2c+ZMd+K\/ZMkS081tn3zySWvdurWX1D2WKlXKrrjiCsufP7\/pxF35V65c2a6\/\/np79NFHrXTp0vbZZ5+5vMqWLevSKi+trOBIJ\/9aXzfQ\/frrr23s2LG2d+9eO\/vss+3hhx92QdK6detc3vPnz7ddu3a54GTEiBG2dOlSZeOm008\/3Q128NNPP7ntbd682RRQ6X5T2o5LlMYfBSEKurSO8v3111+tfPnyLhDr1KlTyloq0913323qHqnrikaPHm379u1zdVL6lIQReiK7Bx980E488URbvny52xcy0jVYKsstt9ySsiUFbgMGDHD7SftLwZq699WtW9fuv\/9+0\/KUxEn0hKoiEEsCuv6oWImStnv3Luty5U02dOZqGzl3k73\/80q765UPrUbdhrFUXMqSRwJ\/bdppT46dbxe\/8ZPt3bc\/bCk0\/481W+2u4bPstqG\/2f7wyWzrzj32\/R\/r3PUkGqhB3enU+vTAWY2tVd1ytnH7bps09++w22Bm8gjoR5sZ331tD\/U63+bO+DF5Kk5N81QgzwOkY445xipWrOiCol69etlTTz3lWmjeeustd4KvwElCaoFQgKTnr7zyihsZTkGRrqFRkFOhQgVTa4k\/4ChRooT98ccf1iPYEtW\/f3+76aabTCfoCoY2bdpkl19+uWm+tjtjxgxTQNW8eXNtwhTUqHXjr7\/+smuvvdYFZhqlrnv37jZ37lwX8Jx\/\/vmmQQzUErJy5Uq3noKgF1980bzXmrljxw677777XL2Uh4KC9evX28EHH2y6Oa\/SpDWpDtOmTXPXCam+KqtawxS0HXnkkW41BSudO3d2Adurr75qSqN6qX4LFiwwtWC5hCF\/FKSpRSutSdcghayS8lItcLVq1XK+2gcqm4LXJ554wrZs2WINGjRwgZz2h5xkqwCvZ8+eprQqo8pavHhxFwirDimZ8wQBBHJd4KA6Daxw0WJWtkJlq1jtIJs+6Uub9vVY2xMMmFq0PdVufvrNrARJuV5+Nhh9ge8W\/G2dn5tiL329MN2NjQoG1Z2enWIf\/JBxV817RsyyVycsslJFC9iDwcDo94faWY9WNW391t2mZUN\/zDiPdAvDwrgXePn+m+2unp1sDsFR3O\/LeKpAvlgprFpKFAR55VGAdNJJJ7mgRvM0Qly5cuVca4+6kWmepj179rjWi7Vr11rt2rWtadOmmu0mteh8\/\/33tm3bP\/1VFcz8+eefbpkCmQ0bNrjn+rN48WLX0lSkSBG9dK1RRYsWtQkTJti8efPcPP3ROhMnTnS\/eLVs2VKzMpwUpCgfL6ECHo0gp9YWBWve\/HCPW7dutc8\/\/9xUT2+5WohUNwVJmnf88cfbQQcd5FpyPvnkE81yk8qqroM7d+50r0P\/qAzKK61JXS1D1wl9XSbY0qeumN78L774wk455RS75JJL7O+\/\/zYFmXXq1DEFmmo58tLpUWVV65P2vReYaj4TAgjkvkDJMuXcRjV63Z3dTrP+110U\/MX2PHv6lsvt71XL7eD6h9p5V99m\/IdAJAVuPrWeXXr8we56o6kL15mCqwWrt1iV0kXsttPqm0bBi+T2IpMXuSCAQKIL5HmApABGJ+qHHHKI\/e9\/\/7OPP\/7Y7r33XjvuuONS2Wu5usopkEm1IPhC3bXUIqOARumCs1L+ecFRyozgEwUX\/hae4CzbvTv1RaRVqlRx89SdT9cc+Sd1DdM6arXKTMuHAgWlD510zZLyCJ3vf61yqW7+eermp9fetmvWrGkK7BT8KQjUMm\/SvHAGWi43tf6kNYUGNFrHm3777TfTvlDrn66nUhdGtQx16NDBtWR56WrUqOFasAKBgHXp0sW1onmWauHSPpWD6uCtwyMCCOS+wOsP32bnNqloGr3uzwVzUgqglqRvxwwPtujvtdqND7eixUukLOMJAjkROKNpVVO3ukAgYK9PXGznv\/SD3fDeL8FWqu9Nw31XLVPEbjq1rqnbXU62w7oIIJAFAZI6gVQBkq5v6du3r6kbmE6sXYoo\/1m0aJHpehV1G9u+fbvrbqeTbHXVUuuHnqsIGrlEjwoY9JiZSYGQutSFS+sFGeGWqSVKXdt04q5uaOecc475p5NPPtkNyFC4cGFTq1a4PPzzdJ2S\/3VWnstELUHh1lFAqPkKMgKB8PcE0LrKQ+kiOSkQ035TQKttqCWpdevWLrhVy5CuH9P2dM2XHNVK5Df0nisw0vKSJUsqORMCCMSggAKm3cGWaAVH9Zo0j8ESUqR4FDiqdlnXtU6j1j0x9r+eGro2SS1J6mZXu0Jxa9e4YjxWjzIjgEAcC6QKkNTSMH36dPvll19SdemKdv3UEqHATCPU6boXBUarV692wdI111xj6nqnAQdUDnVL02M0JwWH6tqmwEKDMagLWbhJgxEowItmWTKTt4K9\/amvgk1ZTS1L0TJTYKTBLnS9lgbT0L2zli1bZgp2NAqiukiq66MCVR1T4Qy9eRrhLqXQPEEAgTwRaNyiVdjrjAoXLWqmH2GCnzN79qRubTf+QyCbAoUL5HNd6zZuO\/CYGjdrta3buiu43Cx\/vkA2t8BqCCCAQPYEUgVI2csiZ2vdf\/\/9Nn78eDfamnLS9TkaYODGG290Ax2olUTX6SxcuNCNIKdgSen8U6NGjUxpFNAonX9Zdp7reh+d\/Cu4CO2yp\/wUDKjMsXJSv3TpUtNAEOrO5nW7Uzk11atXzw0+oeeRnDS6nwzUHVL56joteWggDT1XUKbug7r2SAGSuuKpZU5pvUll1ZDt6p4XbthyLx2PCKQW4FU0BJ4a\/o09\/M5n1vnS3gdkX6NuIytcuIitWbnMZk377oDlzEAgOwKbtu+xPfv2u2HDQ7vRHV+\/vJUuWtCCi9McLS8722QdBBBAIDMCeR4g6WQ6X7581qpVK1M3La\/QGvVMXa\/UpU4n2BoYQV3VGjZsaDoJ99IVKFDADbutk3F1p5sxY4a3KEeP3377rbsGSa0gGrHNy0wn+aeddprrYvf77797s1Me1d0t5UUuPfnmm29MLTe6XsofaMhTo9upK2Cki6LRAdWqd8QRR7gWPi9\/dU1UYKlWLbVIajAMBXDqaqd7PWl\/eWkvuugiU1Cn1jql8+bziAACuS8wf+Y0s2AL0ZGtT7JmbdqnFEDPjz759OAPVHts5pQJKfN5EiWBJMp28oK\/bcPW3Va3cgm75sRDUtX8zGbVrHyJQrZo7VYbN2tNqmW8QAABBKItkOcB0qeffuqGitaw0K+\/\/rr169fPdH8g3YNI9+\/RPZF+\/vlnN5KcN3rdVVddZWqt0DUwGmJbAYtafLRcrT+RQNPNWDWARKVKleyZZ54xlUfleu6550zXzWio7\/fffz9lUxpIQQHdGWecYeoWqGtuUhZG+YmuB9J9j9TN7sorr7SXX37ZOcpTrpofrghqeZNfepO6EYZbV9eMKajRYBYaml022nfapoYvl4\/uG6WyDR482DSsuu7bpG1pv6mMGv5bQZasQwfNCLdN5iGAQPQEPn3nFVsyf5aVr1Ldbnz8Vev3\/Lt2z2sf2a0DBlnZilXst6nf2ojXn41eAcg56QQmzFlj3lDgV7atZR\/fcKw9e+ERNu7W46xLs+ruJrJarmuSkg4nQStMtRCIF4E8D5AU2Oj+OWoF8Vo8Tj31VNOJs+6T8+CDD6ZYKgBS97tVq1aZ7o+kk3e1mui6KXXJmzBhQkranD5RoHXnnXeayqCWkBNPPNEUiBUtWtTGjRvnRmNT2b3t6CR\/\/vz57t5GOvFXi5i3LDceP\/zwQ\/NsGjdubArU1DL39ttvm1poNNS3WuD8ZVG3N6VNb6pWrZp\/lZTn8lH3SF0vphYqDaahAEhDj2v0O41UpzRaQftF+0f7ScGT9pu2qf2oMmu\/Kh0TAgjknYAGYnjwynNt4scfWL78+a1lu4525PHtbMf2rTZ60Iv22PXdbPvWLXlXQLackAIanGHAFwts1cad1rhaKet8ZFWrUa6YzVi6wa5\/7xd7d8o\/t+ZIyMpTKQQQiFmBbARIka+LWg+8QRp00b5GQ1PXsLfeeuuAwSLUKtG1a1fTfZGU1hvYQV31\/CXr2bOntW\/f3qZOneqfbdqO1h06dGiq+WqRUn569BboBF9lUFlUJi3X9u6++27zB0dKr+336NHD3T9J+StIUF5aR49K459UPqXzyqFHvdZ8pdPgDwokNOm55nlTaFpvvmwUnGnkPZVXw2rrHkxavn37dlNrjp7LQOXKzOSV3dum1lUemhQ4aohv3fdIAaEmDdigFiUtUxpvko8G4Gjbtq1puyqjyqoye2l4RACBvBXQ\/Y6eufUK63ZUTTurYWk3XdK6nr356O0ER3m7a2Jy630\/\/M1q3TrWLnr1x3TLp+VKp\/ThEurGs8c\/OtHq9v3c5dfg9i\/srOe\/t0lz14ZLzrwkFvhlykTreVwDO7dpVRs\/ckgSS1D1aAvki\/YGyD\/6Ai1atDANdKDWotCufQq61KozZ86c6BckEbZAHRBAAAEEEEAAAQSSWoAAKQF2v7r2rVixwnQDW7X4eNcDvfvuu6YWL7XQqStcAlSVKiCAQA4EWBUBBBBAAAEEMhYgQMrYKOZTqOucuv1p2G2N\/qfrgdQtUCPHff3116auberiFvMVoYAIIIAAAghkT4C1EEAAgYgJECBFjDJvM1IrkQa78K4H0nU+aj3SPC3L29KxdQQQQAABBBBAAIHsCbBWbgsQIOW2ONtDAAEEEEAAAQQQQACBmBUgQMrFXcOmEEAAAQQQQAABBBBAILYFCJBie\/9QOgTiRYByIoAAAggggAACCSFAgJQQu5FKIIAAAghET4CcEUAAAQSSSYAAKZn2NnVFAAEEEEAAAQT8AjxHAIEDBAiQDiBhBgIIIIAAAggggAACCMS7QHbLT4CUXTnWQwABBBBAAAEEEEAAgYQTIEBKuF2aiBWiTggggAACCCCAAAII5I4AAVLuOLMVBBBAILwAcxFAAAEEEEAgpgQIkGJqd1AYBBBAAAEEEkeAmiCAAALxKECAFI97jTIjgAACCCCAAAII5KUA205gAQKkBN65VA0BBBBAAAEEEEAAAQSyJkCAlDUvUiOAAAIIIIAAAggggEACCxAgJfDOpWoIIIAAAggggAACCCCQNQECpKx5kRoBBBBAIDYEKAUCCCCAAAJRESBAigormSKAAAIIIIAAAtkVYD0EEMhLAQKkvNRn2wgggAACCCCAAAIIJJNAHNSVACkOdhJFRAABBBBAAAEEEEAAgdwRIEDKHedE3Ap1QgABBBBAAAEEEEAg4QQIkBJul1IhBBDIuQA5IIAAAggggECyChAgJeuep94IIIAAAskpQK0RQAABBNIVIEBKl4eFCCCAAAIIIIAAAvEiQDkRiIQAAVIkFMkDAQQQQDKaarkAABAASURBVAABBBBAAAEEEkIgRgOkhLClEggggAACCCCAAAIIIBBnAgRIcbbDKG4CCFAFBBBAAAEEEEAAgZgVIECK2V1DwRBAAIH4E6DECCCAAAIIxLsAAVK870HKjwACCCCAAAK5IcA2EEAgSQQIkJJkR1NNBBBAAAEEEEAAAQTCCzDXL0CA5NfgOQIIIIAAAggggAACCCS1AAFSgu1+qoMAAggggAACCCCAAALZFyBAyr4dayKAQO4KsDUEEEAAAQQQQCDqAgRIUSdmAwgggAACCGQkwHIEEEAAgVgRIECKlT1BORBAAAEEEEAAgUQUoE4IxJkAAVKc7TCKiwACCCCAAAIIIIAAAtETyEqAFL1SkDMCCCCAAAIIIIAAAgggEAMCBEgxsBMoQiwIUAYEEEAAAQQQQAABBMwIkDgKEEAAgUQXoH4IIIAAAgggkGkBAqRMU5EQAQQQQAABBGJNgPIggAACkRYgQIq0KPlFVaB69erGhEFOjgHvAC1buZqVrVSVCYNsHwPesVS5RAGrXJIJg+wfA96xpM+kcsHPJqZqhoEzyLKDdyzxmDMBAqSc+bF2LgsMHjzYxo8fz4RBto8BHUM6bHs98ord\/sZoJgyyfQzoGNKx9GTHaja4a00mDLJ9DOgY0rF0bf9X7a43RzNhkO1jQMeQjiWmnAkQIOXML3NrkypiAv369bPu3bszYZDtY2DgwIHueORY4n2U088S71h6\/5n77MXbr2LCINvHwOfvveo+l575YZf1+3oHEwbZPgbe\/X23O5b4kzMBAqSc+bF2Lgv88MMPxhRbBvG4P3TYxmO5KXPsHfs6lv749SdjwiCnx4COpV\/X7LVf1+xjwiD7x8DqvTqUmHIoQICUQ0BWRwABBBBIWAEqhgACCCCQhAIESEm406kyAggggAACCCS7APVHAIG0BAiQ0pJhPgIIIIAAAggggAACCMSfQA5LTICUQ0BWRwABBBBAAAEEEEAAgcQRIEBKnH2ZiDWhTggggAACCCCAAAII5KoAAVKucrMxBBBAwBPgEQEEEEAAAQRiUYAAKRb3CmVCAAEEEEAgngUoOwIIIBDHAgRIcbzzKDoCCCCAAAIIIIBA7gqwtcQXIEBK\/H1MDRFAAAEEEEAAAQQQQCCTAkkcIGVSiGQIIIAAAggggAACCCCQNAIESEmzq6loUglQWQQQQAABBBBAAIFsCRAgZYuNlRBAAAEE8kqA7SKAAAIIIBBNAQKkaOqSNwIIIIAAAgggkHkBUiKAQAwIECDFwE6gCAgggAACCCCAAAIIJLZA\/NSOACl+9hUlRQABBBBAAAEEEEAAgSgLECBFGTgRs6dOCCCAAAIIIIAAAggkqgABUqLuWeqFAALZEWAdBBBAAAEEEEhyAQKkJD8AqD4CCCCAQLIIUE8EEEAAgcwIECBlRok0CCCAAAIIIIAAArErQMkQiKAAAVIEMckKAQQQQAABBBBAAAEE4lsg1gKk+Nak9AgggAACCCCAAAIIIBDXAgRIcb37KHx8CVBaBBBAAAEEEEAAgVgXIECK9T1E+RBAAIF4EKCMCCCAAAIIJIgAAVKC7EiqgQACCCCAAALRESBXBBBILgECpOTa39QWAQQQQAABBBBAAAFPgMcwAgRIYVCYhQACCCCAAAIIIIAAAskpQICUKPudeiCAAAIIIIAAAggggECOBQiQckxIBgggEG0B8kcAAQQQQAABBHJLgAApt6TZDgIIIIAAAgcKMAcBBBBAIMYECJBibIdQHAQQQAABBBBAIDEEqAUC8SlAgBSf+41SI4AAAggggAACCCCAQBQEMhUgRWG7ZIkAAggggAACCCCAAAIIxJwAAVLM7RIKlMsCbA4BBBBAAAEEEEAAgRQBAqQUCp4ggAACiSZAfRBAAAEEEEAgqwIESFkVIz0CCCCAAAII5L0AJUAAAQSiJECAFCVYskUAAQQQQAABBBBAIDsCrJO3AgRIeevP1hFAAAEEEEAAAQQQQCCGBAiQorozyBwBBBBAAAEEEEAAAQTiSYAAKZ72FmVFIJYEKAsCCCCAAAIIIJCAAgRICbhTqRICCCCAQM4EWBsBBBBAIHkFCJCSd99TcwQQQAABBBBIPgFqjAACGQgQIGUAFMnFtWvXto8++si+\/PJLa9myZSSzPiCvzG7rsccesylTpljv3r0PyCMzMwYNGpSqPuedd55NnDjRlG9m1icNAggggEDiCdSo29BuHzjYPpi+3D6eu9FNen7rM29ahSrVE6\/C1CjbAsUL5bPhl9W3b2841I6tVSLDfC5sXsGm39rEPuvV8IC0VUoVtCc7H2zTbmli8+5qanPuPMImXNfYrmxV6YC0zEhUgcjUiwApMo7kggACCCCAAAJBAQVHtwUDoVandrY9u3fZ9+M+cZOeH3\/62Xb3y+9b9Vp1gyn5h4DZvR0OssZVimaKom6FItatRQUrWTj\/AekVaD12Rk3r1KSs7du3374MBubfLtxs5YoXsOvbVLGbTqx6wDrMQCAtAQKktGSiMH\/RokV29tlnW\/v27W3q1KlR2ELiZElNEEAAAQTiU6DD+ZdYzbqNbOn82dbvotPskWsvcpOer1yy0GrWb2ztzuken5Wj1BETUEDzaMea1vHQspY\/EMhUvlcfV9nqBIOkcIm7H1XRmtcobn9t2m23jlpq1364yC4fstBe+OYv2x9codNhZa1p9eLBZ\/xDIGMBAqSMjUiBAAIIRFKAvBBIaIGqNWu7+s2d8aP9uWCOe64\/ev77j5OtQIGCVq\/JkZrFlKQCx9cpae\/2qGdnNy1nO\/bss917FcKkj3FB8wrWtm4pW715t23fve+AxLXKFXaB0E\/LttrEPzalLJ+5Yqtt3L7XyhQtYEqTsoAnCKQjkNAB0r333mvfffedXX\/99akIdH2Mrrt57rnnUs2\/4oor7NtvvzWtpwX169e3gQMH2rhx41w+WkfX17zxxht21FFHKYmVLl3a3nvvPRs\/frx17NjRzfP\/ufXWW926yjPcdUG69kd59ujRw123M2HCBHdNkB5VzqpVUzcJ6\/XTTz9tWq7yqGx9+\/a1J5980l37o2uA\/NvP7vPjjz\/eVE+VTdvR9mRRq1atbGV55JFH2iuvvOLKqPyUr\/LXdrKVISshgAACCMSggNkDV51nnRuVtefuvC4my0eh8l7g8mMq2aFVitrSdTvtlcmrbVcGAZK61l3YvLypoemT39fbvjDxVL\/RS61J\/5l24\/DFqSpYoURBK1Iwn+0IBlWbduxJtYwXCKQlkNAB0uzZs2337t3WuHHjlPoroKlRo4Z7Xa1aNatZs6Z7rj9NmjSxvXv3mtZr1qyZPfXUU3bEEUfYkiVLbPjw4fbZZ5\/ZmjVrrFGjRnbzzTebgpWNGzfazz\/\/bEWKFLHmzZsrm5RJ2zoyGBhs3brVvvnmm5T54Z507drVtE0FaNrO5s2brU2bNnbPPfcEf20r4FapXbu2DRgwwI455hhbu3atjRo1yhYsWGCnn366W9clisAfBVn33Xef1a1b11loYAkZqHwKxBQ4ZmUzbdu2tYcfftgaNmzoyqv8ZKz8VT91O8xKfqRFAAEEEIg\/gaLFS1idQ4+w\/fv32+rlf8ZfBShxxAS2BYMVBTrd3llgfwVbhDLK+LJgQFWvQhH75o\/NNnf1joySu+XqwtfjqIrW54SqVqpIfpsebFkaP\/+\/liWXKKt\/SJ80AvkSuaa\/\/vqrKYCpWLGiKbhQXRUsVahQwQVCCmB0kq75Wl69enUXePz444923HHHWalSpVyLx2WXXeZaaB544AG7\/PLLXcCk4KhVq1Za1X766Sfbtm2bC8SqVKni5umPAiZte+XKlS6N5oWbChUq5GYriLjrrrtM27n\/\/vtt\/fr1dvDBB5sCNyU455xzTMHd5MmTTQFV\/\/79rVevXvbxxx+nBFFK559KlCjhgiq12oSbFIT506teXbp0cfm9+uqrLn8FRT179rQRI0aY6nf11Vf7V0n3uYwvvfRSUzlUTs9S5R48eLAVLFjQzj33XBdsppsRCxFAAAEE4lrg3F43W816jWzLpg02Y\/LXcV0XCp8zgauHLrI+I5bYqk27M8zonKblrH3D0vbnhl02cNKqDNMrQfejKtiUPofZ3adWt+plCtnkhZvtgc+XaRETApkSSOgASa0UK1assLJly9qhhx7qQBo0aGCFCxe2mTNnmgKTOnXquPlarnTLly83Dabw3HPP2QknnGB33323W+792bBhgy1dutS9zJ8\/v3ucNGmS\/fnnn6ZgqEWLFm6e\/hx99NFWvHhx8wI1zUtrUkuQurF5y2fMmOGCNQUQKqcCE+W9NdgapRamPXv+ayZWF7+\/\/vrLWzXV486dO23+\/Pk2a9assJNaxPwrHH\/88S5YWbhwoX3wwQf+Rfbpp5\/aunXrTGZqRUu1MI0Xyu+ggw6yZcuW2euvv54q1YcffmjaPwrKvGAzVQJeIIAAAggkhMAZPXrZ6Rdcbvny5bdJn3xokz4dlhD1ohLRFVArkIb1LlwgYMNmrLMFazPXerRj9377at5G+2LuRtu4fY+1PqSkvXb+IaauetEtMbknikBCB0jaSQoMFBAdcsghemkNGjQwBQ1qhVH3O73WgsMOO8wFTApm9NqbFJh06tTJbrnlFnv++eddt7Zjjz3WW+weFaxoVDoFMt79jdRycvjhh9uWLVvcdU0uYTp\/\/v7771RLlae6IeQPBmEKvBRkKM9Nmza5AM6fWC1Uoet7y1XHF154wdRyE25SEOml1WPlypWdg7Z7ww03uK6E6k6oSddYBQIBK1q0qAuilD6jSV0YixQp4gIhteb50+u1Aku5qbujfxnPsyvAeggggEBsCZx9xY120Q13mbrYTRg91F6+\/5bYKiCliVmBW06qZo0rF7XvFm2xV74L\/0NwuMJ\/OONv10Klkeyu\/GCRu9apQTCfa4+vHC458xA4QCDhA6TffvstpfubAgx1WVPXNXWLU1ChLmtqwVCgpOBD1xNJqUyZMm7QBLWi3H777W54bnV127VrlykgURr\/NG3aNNP6us5G+Xnd69QapS57\/rThnqtlJtx8BSrFihUzPWoKl0bzFGzoMaeTAjHlUa9ePVOXPv+krnfqnqiARo9Kl9GkMgcCAdelMaO0LEcAAQTSFWBh3An0vOV+u7D37VYk+D028ZNhweDo5rirAwXOGwEN\/33GoWVt9ZY99tbU1dkuxIzlW+2bhZtt\/36zhsEgKdsZsWJSCSR8gKQWJAUfagnS4AblypWzxYsX25w5c0zd0tStTt271HKi1zNmzHAHQJ8+fUzdw9SlTtfgnHXWWa7Lna6XUTqXyPdHAZK6yam1RyPcqXudWloUcKk1yJc0W081eISmtFbWttJalpX5Xt3Gjh1raikLN6nr4dChQzOVrcrstYRlagUSIYAAAggkhEDvhwfamZdcaxp6bOz7b9rTt15h27duMf4LL8Dc1AKtapew0kXzW9UDnAlxAAAQAElEQVRSBe3tbnVt\/l1N3fRE55qmrnfqLqd5n\/VqmHrFMK\/UzW5vuKHvwqRlFgISSPgAadWqVS4g0oALCoQUSCiQUeUVJKk1RPN1rdDcuXNNwYyCKbUEqXva+++\/bxp1TfloHbVCpdV6om52SqMASd3r1KLkzdP8nEy6hketRKqHBpTw56UWK03+edl9rmBSrWS1atVyAzX489F1RxpoYeTIkabR+fzL0nqu67V27NjhBpeQqz+dLNWCp+3pWiT\/Mp4jgAACCMSvwI2PvWwnd7nI9u3dax8PeinYckS3uvjdm3lT8ml\/brWRv647YPpy7kbbuWefux+Slo8LvlYJP7yknv3a73Dr166aXqaaKpcsZAXyB2zTjr2p5vMi1wTibkMJHyBpj+g6G3X1atmypbv+SN3uNF8BkoIgDX6glg5v\/vbt21O6hKl7m9J6U7du3cy7XiZ0mbrSKShS9zqlUSCmFiRv3Zw8KkBTK5UCudNOOy1V8HLhhReaWsBykr+3ru5PpCHEdc2W8vXmFyhQwPRawaFamUKv1fLShT5qeHMFdwrgLrroolSL1Ronp9WrV7t7RaVayAsEEEAAgbgU0IAMrTucaXv37LGRb71gg568Ny7rQaHzVmD4L+vs1lFLD5i+mLPRgvGRbdq51y176uuVrqCzV223QvnzWZs6pVINxnBC8HWbOiVtz979NmXRZpeWPwhkJJAUAdIvv\/xiGv1NLRa6\/kjXBQlGjwpo1Iqk65F0XZLmq6VGwYiCKg2n\/dBDD1m\/fv3s3XfftQsuuMANHa51SpYsqeQp07x589x9g9RtTzMj1XqkvDQNGzbMDXbQunVrU8uWyvTyyy\/bGWec4a5RUpqcTjLRdtQtToM6KH8NUKGbup500kmmLodDhgwxtbRlZluyfPPNN91gFRrsQvkoP+XbvXt32xv8dVGj2YW7risz+ZMGAQQQQCC2BE7s3NWKFC1me3bvtqNP7GADR393wHTtg8\/GVqEpTdwLvP3jWpu3ZrvVq1jE3utR1144t7a9fsEh9uzZtaxiyYI2dckWe21K9q9linsgKpAlgaQIkNSKo65ektGoaWqN0XMFA94w1xrW2n+SrmG+1ZUsEAjYySef7G7GqlYU3XtI9wNStzC1sigf\/6TR8TRKngIvtSj5l+X0ucqr4EKBnFpyOnfu7G7mqmG\/\/\/jjD1OZ1PqT0+0oANLw5moBU7c63chVXe7U4nbvvffahAkTsrQJpdd6yk\/3nVJ+ylev77vvPsvs9UxZ2iiJEciiAMkRQCDnAocfc4KVq1TFZVSsREmr1eCwsFPVmrVdGv4gECkBDQHeZ\/gS+3zOBiuYP2DtG5R2rUnbdu21t6auseuGLbKtu\/ZFanPkk+ACSREgaR\/qxqQacEABhl57kze\/b9++3iz3qBYSDc7Qrl07N1iBbqh6\/vnn2yeffGJvvfWWG7BBAzm4xL4\/ukanbdu2ptYStSj5FpkCHAUH7du3N691aeDAgS5\/PfrT6rluzho6IIIGmOjdu7dpG6qPyqfWGAVvao1RYKZ1w21L80Mn1Vv5hG5fXePUgqTta7ke9To06FMZ\/fVRsKO0yte\/La2n9bXMn5+240\/HcwQQQACBiAvkWoYzv59oFx\/f0M6oXyrd6a6enXKtTGwotgV0HVHTx2facc\/+blMWb8mwsF76016ec0BaBUnXDVtsRz7xq9V\/aIabWg343R75cjnB0QFazEhPIGkCpPQQ4mWZuqeNGTPGdD8if5kVdOgaJF3Lo5vC+pfxHAEEEEAAAQQQSFwBaoZA5AUIkCJvGrUcdS1ViRIl7IYbbjC1bt18882mlp+bbrrJXYOkrna65idqBSBjBBBAAAEEEEAAAQQSXCBmAqQEd45I9V588UXTgAcacEL3WTrnnHNMw4nr+iNdM6RrhyKyITJBAAEEEEAAAQQQQCBJBQiQ4mjH67ooXf905plnmq6J4lqeuNl5FBQBBBBAAAEEEEAgTgQIkOJkR1FMBBBAIDYFKBUCCCCAAAKJJUCAlFj7k9oggAACCCCAQKQEyAcBBJJSgAApKXc7lUYAAQQQQAABBBBIZgHqnrYAAVLaNixBAAEEEEAAAQQQQACBJBMgQIr7HU4FEEAAAQQQQAABBBBAIFICBEiRkiQfBBCIvAA5IoAAAggggAACuSxAgJTL4GwOAQQQQAABCTAhgAACCMSmAAFSbO4XSoUAAggggAACCMSrAOVGIK4FCJDievdReAQQQAABBBBAAAEEEIikQPoBUiS3RF4IIIAAAggggAACCCCAQIwLECDF+A6ieNETIGcEEEAAAQQQQAABBEIFCJBCRXiNAAIIxL8ANUAAAQQQQACBbAoQIGUTjtUQQAABBBBAIC8E2CYCCCAQXQECpOj6kjsCCCCAAAIIIIAAApkTIFVMCBAgxcRuoBAIIIAAAggggAACCCAQCwIESNHZC+SKAAIIIIAAAggggAACcShAgBSHO40iI5C3AmwdAQQQQAABBBBIXAECpMTdt9QMAQQQQCCrAqRHAAEEEEh6AQKkpD8EAEAAAQQQQACBZBCgjgggkDkBAqTMOZEKAQQQQAABBBBAAAEEYlMgoqUiQIooJ5khgAACCCCAAAIIIIBAPAsQIMXz3kvEslMnBBBAAAEEEEAAAQTyUIAAKQ\/x2TQCCCSXALVFAAEEEEAAgdgXIECK\/X1ECRFAAAEEEIh1AcqHAAIIJIwAAVLC7EoqggACCCCAAAIIIBB5AXJMNgECpGTb49QXAQQQQAABBBBAAAEE0hRIqgApTQUWIIAAAggggAACCCCAAAJBAQKkIAL\/EEgAAaqAAAIIIIAAAgggEAEBAqQIIJIFAggggEA0BcgbAQQQQACB3BMgQMo9a7aEAAIIIIAAAgikFuAVAgjEnAABUsztEgqEAAIIIIAAAggggED8C8RrDQiQ4nXPUW4EEEAAAQQQQAABBBCIuAABUsRJEzFD6oQAAggggAACCCCAQHIIECAlx36mlgggkJYA8xFAAAEEEEAAAZ8AAZIPg6cIIIAAAggkkgB1QQABBBDIugABUtbNWAMBBBBAAAEEEEAgbwXYOgJREyBAihotGSOAAAIIIIAAAggggEC8CeR9gBRvYpQXAQQQQAABBBBAAAEEElaAAClhd21iVqx69eoWTxNljb395b0z2Dext2\/ibZ94x1LZytWsXKWqTBhk+xjwjqVKxQJWuTgTBtk\/BrxjicecCRAg5cyPtXNJYOXKlfbDDz\/Y4MGDbfz48UwYZPsY0DGkw1aPHEs5ei9lex8kiruOIR1L1zz6it355mgmDLJ9DOgY0rHU\/8Qi9ub\/FWXCINvHgI6hGQtWmM6bdEwxZU+AACl7bqyVywJ6o\/fv39+uvfZaJgw4BjgGOAY4BqJ8DPBdw\/dt\/B4DD9x2XS6fpSXe5giQEm+fJmyNFCRNnz7dmDDgGOAY4BjgGOAY4BjgGAh\/DOh8Kd2TQRZmKECAlCERCRBAAAEEEEAAAQQQQCBZBAiQ4ndPU3IEEEAAAQQQQAABBBCIsAABUoRByQ4BBCIhQB4IIIAAAggggEDeCBAg5Y07W0UAAQQQSFYB6o0AAgggENMCBEgxvXsoHAIIIIAAAgggED8ClBSBRBAgQEqEvUgdEEAAAQQQQAABBBBAICICaQRIEcmbTBBAAAEEEEAAAQQQQACBuBIgQIqr3UVhIyJAJggggAACCCCAAAIIpCFAgJQGDLMRQACBeBSgzAgggAACCCCQMwECpJz5sTYCmRKoXbu2ffTRR27S80ytlAuJzjvvPJs4caINGjQoF7bGJvJa4NZbb7XvvvvOxo0bZyeddFKOi1O1alV74IEH7KyzzkrJq3fv3jZlyhR77LHHUubxJDEEOnbsmGq\/6rMsK59r+pyZGPy80edONkUyvZq2peMwo0nlVz2Usdb58ssvrWXLlnrJFGEBOcs7N4y1D7UdbU\/bTasq2uc5OSa1vraj7Wkb3uefHvWaKX4FCJDid99RcgQQQCDTAqVLl7YjjzzSdu\/ebUWKFLETTzwx0+umlfDGG2+0E044wQoWLJhWEuYniIBOAG+44QarUqVKXNVo+fLlNmvWrDSnBQsW2Pbt2+OqThQ2UQWoVywJECDF0t6gLAjkssDQoUPdCW7Pnj1zectsLrcFFMhUq1bN\/vjjD9u0aZM1bNjQ1AIU6XIMHDjQjj32WOvbt2+ksya\/OBfQ54yOQ33u5FZV1Dpw2WWXWVqTjtNVq1blVnGSejuLFi2ys88+29q3b29Tp05NagsqH\/sC+WK\/iPFVQkqLAAIIxKLAUUcdZQUKFLAffvjBli5dahUrVoxIN7tYrCtlQgABBBBAICcCBEg50WNdBP4VOP744+2NN95w1\/Ooz7uu8XjwwQetTJky\/6YI\/+CtN378eHfdhreufoWvVatWykrqz6xl+rXzpZdectvRtSRjxoyxm2++2Z34eonVv1+\/mj711FPWv39\/mzBhgss7XJm8tOpH7a2v5+q3resNBg8ebJMmTXLXrYwZM8Yuv\/zyVNvSOmqFePrpp1NtR+V88sknXTm1DaVjSlsgq+Y6ru666y774osv3L6ZPHmyjRo1yi6++OID9o+2Wr9+fTviiCNs27Zt9ssvv9hPP\/3k0rVp08Y9Kk3o5B2bOpZ07PmPn9r\/XlOn9QsVKmR9+vQxrx++d6yGXoPUrl07e\/fdd90xofx0XOo4V9m8bXv5ykPH3\/Dhw01106TnmueljbdHlf2DDz5w7yfVX676zFDg6q+Lgthrr73WRo8e7eruf58XK1YsJaneV8pD73991mj\/KF+56n1fqVIlu+aaa0yfEcpDafU+1bGTkknwifJUHl46WetY6tGjR3DpP\/+0TwcMGGAlSpQw7S9tJ3T\/tm7d2rSPtL4mPVed\/8nhn7\/aryqHyq45etRrdd3TZ4ZXB83T55y2pXTepLLec8897ho6lUF1VTluueUW9xmncnppI\/WoOmR2v+n9JzvVX+Yyla32aaTKk9l8qlSpYiq3PiPUouut573HZKzyevP1+PLLL5u+i1RnvZa\/3qPaL6qPzLWe\/7hV19333nsv1Xpa15u86x7vvfde87btfVYojY6JWPy+Cf3807Emi1q1aqnYWZ4y8\/mX5UxZIaoCBEhR5SXzZBC44IILTCcodevWtdmzZ7sT1Q0bNtjJJ59sjzzySJonoPoS0pe91lMf+WHDhrmTzF27dlmLFi1cF6XQL9ZTTz3VGjVqZNOmTbOxY8davnz5XJeFhx56yEL\/0\/UmxxxzjM2ZM8eVaevWraYPaQUu+lILTe9\/XapUKdNJS9GiRd0Jlr4YdXKik6ZLL700Jam+8HTipO2sXbvWbUd9+k8\/\/XRr1qxZSjqeZCyQWfMyZcqYgl8Zq6ucjoOvv\/7atH+0b3QiEnrc6CRc+auLy48\/\/uiOH62r\/adloaXL6Jhev369Oy7mz59vOl4VRI8YMcK1TIXmxdl8iQAAEABJREFUpdfKTwFd9erVbebMmW6wkiVLlrhjRMejTq6VzpsUdCvo2rx5synfX3\/91cqXL+8CsU6dOnnJIvwYvezOPfdc00l8uXLlXICkE8LFixebujnK5fDDD3cb1357+OGH7aKLLrL8+fPbV1995d7ne\/fude9zWWn\/u8T\/\/lGXNZ3MKfD97LPPbMeOHabA9dlnn7VzzjnHvf91jOj9r\/epXP9d1f2A89xzz7m8tQ2l844l\/Riik3ul1eeN8t65c6etXLnS9Fn1zTffaJGbtG+uuOIK27dvnwvssrq\/9Fl52mmnueBdAcaaNWtcQK8BQHQsaCP6zHrmmWesQ4cO7pohlWf69Ol2TPAzTu8FpYn0lJX9ps9gGeh9KENZylRdyrRPtW8jXb708lO3QR1jKs9hhx2WklTveX0W6IeNBg0apMzX94q64Oq9\/fvvv7v3pj5n9MPKkuB7VQGvzLVvlFbHhvbNxo0b7eeff3bXNTZv3jwlPz3RPtP3kI49\/\/GiZf5J5Yml7xsF7vfdd5\/pu1nf6Xq\/ykDfaXoPKnD0lz+j51n9\/MsoP5bnjgABUu44s5UEFdAXRJcuXSwQCNirr75qvXr1cq02OrnQyWjjxo0trS\/v4447zvQlNWTIELvuuuvcSa8Cpttvv90UbOiLrGnTpqnkFBC98sorrtVIJw+33Xab6QtLAVXoqGT6Qtav0F6Z1P9\/4cKF7kNfwVmqjENe6JdidcNSPfRrtL4M33\/\/fReQ6UvCS64TsBo1arhfurt27erqru19\/PHHaQaG3ro8phbIrLlOwnSCoi9u7R8dBzrJ1rGgwLxVq1YHHHO6wF7Hg05k9uzZ405oFMhqmzoO\/SXJzDGtE3D9iqyTZa2rFqkXX3zRnTzrtX\/SyYROEDRPx65+5ddJhq4J0QlXhQoVrFu3bqmOF5VLJ+VKo7Q6phSE6WRPJ1zKK54m+QcCAXvzzTdN+0p1Ut3kpjp57\/Pzzz\/fjaC2YsUK0wAY+jzQ\/r3yyitNJ7s60dXJm7\/uxYsXN\/2yrfeo0up9qoE4tB\/ffvttu+mmm9xIg9qmTlQVlFUJti4oD+Wl\/TN37lzr3r27S6fyqQVLn0EKWvS5oh9IPv\/8czfAh4JWnTh\/8sknysJN+hz7\/vvvzf8ZkJX9pRNkHRuqgz5vdIxocAW1gnkn3frM0gm9v6yqm1o99LnoChLmz4UXXuhal1SH0EmtITIIs5qbldn9ps94\/dDw119\/mexkqH0hU5VX+Wjfukxz8Y8+IxSk6UTf\/t2ujiEdcwpmDz74YFMQo0VNmjRxz\/W5oO8ufS5ov8hIx6qOH9VJnzkKFnR86bNG6+o4Vuu0vu+8Y0vzte\/UlVefE0qjeeEmvd+j9X2joE8tXKH73nut499fJtVL3+n6vPS+01V3fX\/qxxrV7+qrr\/avku5z5Z\/Vz790M2RhrgkQIOUaNRtKRAF9QehLXIGHujN4ddSJqi5CDQQCrsXHm+9\/7Nevn+nXX33B++frl+B169a5X5D1K7J\/mX59V0DlzdNrfdDrJEm\/Invz9bhs2TJ7\/fXX9dRNKpO6NgQCAQtN6xL4\/qhVQL\/4aR1vtn4V1q\/TalXSPH1RKDDTSZdOdHXirfma9IWkkwU9Z8qcQFbN1V3Nv38U\/KgbjE5+\/F1qtI90gqQWIwUdXmn067tOpI8++uhUgzXk5Jj28vY\/6hhXy4mOVf+xq+NFv8zqRDz0xwAdUzohVxovL7Wyykj18+bF06Pey\/Xq1XMtfSq36nb99de7C9YVyGie3peBQMAUfMybN0+z3KQTTHWV2r9\/vwug3Mx\/\/+h9pi5Q\/750rdhy0rGh97A3Xye1ctWJn97DetRxojz1\/lV6L622rWvV9Lmi48Obn9aj8g3dX\/q8UDnUupTWet58BYTqjua9Vn1VXpl5+9uz0Qm7v6wffvihKQjx1g19VKClYyfcpABi9erVoaukeq0yZLTf1AIq0wkTJpjsvAxUTpU3EAgcsN+8NNF81HeJ9k2tWrVSRh\/UZ4FafRRwlwm2Rh9yyCGuCPrRRU9koke1LOq9e\/fdd+tlyqQ6KZjRDNnoUcHwn3\/+6a5r1OeN5mnSsaNjSMeCtql54SYdJzpWlbe3XOtE4vtGgZt6UYTb\/5qngN\/bph51nClICv1O17JPP\/3U9N1cp06dNL\/Xlc4\/yTCrn3\/+9XmeOYFopCJAioYqeSaNgH6d0q+n+pLVCY+\/4t4XjPrI++eHPtfJoX5hUsD02muvua5L+hILTafX6tKkR\/+kD3J9wdSsWdM\/2\/SFFfqlpC8\/pdWv9qHp\/SvrV0eduPrnqX46mSpSpIgpODrooIPcL4468dYvjv60OsH5+++\/\/bN4noFAVsx10qMTyNAsvWNBx6W3TCcs+iVYx8OMGTO82e7aJR0fCvB1UuAt0Lo5Paa9vPSoEzCdSOmETK\/9k45HdenRyaXSecsUuGm+91qP8tGj94u3nsfLpB9L9P5Ri4yCEQVEaiXRiatXB70f9b5U3cO9z2Wl965OavWZ4a2n9NqP3mvvUe9L\/zGiFgPPUGnU8qvjQu9ptSqp9cY\/Va5c2XWZ0\/Gg9OlNKkPo\/vLSZ2Z\/qayhdVBZddxofc9G9ZeDl7ce5aoAS8\/DTQpQ1AISblLLpIKacOtpXmb2m9Lp81AG6kLqN9Rz77Nc+1Z1UfrcmhRkKIAuW7asu\/5HjtqfmqcfSBS8aN+rXGqd0+eKgip\/+VQ3dWtVF9Hnn3\/edaNWYO1Po30gK31uqLVMy5Snuo5u2bLFvv32W81Kc9K+jtb3jYIutXyF2\/+ap+8qf8F03KseOvbU7U\/70JvUihkIBEyfVwqi\/Oul9Vyfa8orK59\/aeXF\/NwVIEDKXW+2lqZA8i3QyZFaj9555x3TL8mdO3d2F0DriyJccKGTAy1LS0q\/CPuX6UvQ\/9r\/PBAIuBYqS+M\/fWGp6164xdqOviD0oa8pXBrNCz3h0TymtAWyYq60OuFNO7d\/lugkRS1C2k86WdGvtGpx1DRo0CD3i69OBkJPeP5ZOzJ\/ve5POoHMbI66L41ObMKl17EXbn4sz1Mrh65R0S\/ZKqdaJNT1S62A+gzQZ4H2USAQMAUsOuFUusxMutYkXLqM8lFgrACpcOHCpsBN3WX9k67t0b7TMRQuf\/+89PaXP11az9P6rJBJkeAPMnoMBAJpre5+1U9zYQ4WZGa\/KVhVFzG9j9T11G+o57q+SsvkrJaEHBQny6vqOFLrmlrh1LVOwZr2p07WNV+fI+oCpq5xCuD0I4qCKm1Igbh+3FPPCHX71rVU6oan76HQoELp1TqtQFcBl4IHr3udfjzTdY9Kk9akcsTK941++FM59R7V\/vNP6nonJ+1PPSpdRpPeQ0qTlc8\/pWfKewECpLzfB5QgCQUUZGjUJl0Aq1\/977vvPneSouZ4\/bKsX91CWdL6UNbJg9LqJEWP3qRfwrzn3qO2GwgETF+coem9NJl91JeaprTSx+OJbFp1yfH8CGUgb03a594Xb3pZ6yRFvxin1c1ELRW68F6\/HqulKb28srvMC+QKFiyY3SwSYj11g7vkkkvc+1wX7as7pLoQ6TNAv1RrvyqoCQQCqa7Hilbl9WOLWgzU8qPR7hQkh5t07UW0ypDZfD2btNKrJSStZTmdn9F+U1AhR32ear+GM9Q8BRgKFnJanqyu\/9tvv7mBVPQeV\/Ci7xG1wul+aPqeUXCuwEeBqAZn0HeDtqHBPNSyrB8qdA3OWWed5bqEa+CKcD++KUDS9Uu65kjXY6l7nb4D1PXXy1P5ZnfSMaAprfW1rbSWZWW+VzcNsqH9Fm7S93Rm7+XF519W9GMrLQFSbO0PShNnAvow1S9q+jVWwYe\/+Oo2p1GoNLSuf76e6wtJF8jqi1W\/IKv\/vr6ItEwntPpFUs9DJ+\/XLf985aMvPf0q6J8frkz6VUwnqip3Wr88+\/NI77mucdIvv\/oVWr+i+tPqF0RN\/nk8z7mA39y7ZsCfq7pz6FjwuhzpJEUnjzrxuSR4cq4uJf5JQbp+udWvxSeeeKLLSsdGdo5pt3KYP\/oBQCc2+qU6dLHqoO4\/OrlUutDlifBa3Zo0XL4GTNEAEwpWdY2Ruu1oYAJZq2VB13UoaNGJqn7RD627rLRv9TkRiRNtbUtl0fGhz4XQ7anL78SJE00DRYQuC30d7deejeovB\/\/29Lkb+vnjX57d55ndbzr51z7RftP7L3R7GkpbQ2drII3QZbnxWu99BcHqUqnvHX3n6IcRBUl67+saMXWL0w8lCqZUJnWrUzClVg8N+qFrBb3vC7VApdV6om52Wl8Bklqs1aLkzdP8nEz+z77Q\/a3vGk05yd9bV9cY6T2pwFHHljdfjzr2NADRyJEjTe9lzcto0udaMn\/+ZeQTy8sJkGJ571C2mBdQlyVdf6QPbP2y5hVYH6z65UndKvwX7XrL9cuxvlgDgYC7t4g3X+spsPK+gHTy4i3To77g2rZtq6du0oe0ulDpCzq0n3domfQFcsopp7j1QtO6mVn8oy9M\/WqoMqqLjsruZaHuQ+FasLzlPGZPwDPXyZh+0VVg4+XkHQs60VEXOu1vtSDpdVonKeoqo4vxlYeOLZ38ZOeYVouW8gg36SRbJx064dKx7aXR8aJf1XWs61oZ\/\/VRXppEePRO7hUIqruVv04lS5Z0LxUg6ons9bmg4fz9AaX2pd67cs6ou5LyycykHzf0\/lWeGoVN2\/DW0wmuuoupRSt0vwQCudPC5ZXFe5SNyqNf7\/3HvT531TripYvUY1b2mz5PFUxoxD91ZfPKoM9gfTYqsFOg4s3PzUcF0xqoQp\/HOqb0A4jXjU6BkgIk+ek9qkELVDYdjzqp13N1z9OjN2nESf2Ip9ehy3RsKijS547SqEVJLUhKm9PJ++yL9veNPq\/044GCXX2PmZkruj6v9FqfV35DtzCdP8pPtsn6+ZcOTcwvIkCK+V1EAWNZQCeYuj+EynjVVVe5obr1y6t+dVOXJfXz1nMt90\/69U6TvmDUvUa\/0mpSWp2YKODRl6o+jP3rqbXmzjvvNF3PoOnxxx939zJRNxB9SfvT6gPdK5Py1pCl+lVMw\/F6Zfanz85z3Q9FrRUaxUllV93VInbGGWeke41TdrbFOv8IaCAPHTv6NVOjFGrfeseCTna0fzUimE5y1d1FJyw6cfln7QP\/avhdtSToF3OdfGblmNYv0zpOtb\/VTct\/ku1tST8QeKPX6XjUL+m64FvDhOvkUce6lisw8NZJtEfd20f7QU56f6j1SENlaxho1Vv7S3XW9R4KZnVyqfuL6eJy7V\/vvatrmPQ+U9pITBp2XJ9ROkHWNrQtHUu6f5uCEJXFK5vKrxNnHSdKpwvWI1GGzOahVjedcOtEUy1yKoMMdUzpsy6tfHRM61hLa9L+8P\/o5M8ns\/tNn6d636nVXvdqkqHKp4F65CXjSO43fxkz81wBkYz0faOeBjrmtJ5aN\/RcQbLepwpCNBB3ef0AABAASURBVN8fPGvodtVHn+26Zk4\/cmi53vdegK91NCkPfTbpxwC91vGjx0hNufF9o4BS21EwrtZ2HR\/e55UC4Kx+XslEn28y0LGajJ9\/qns8TskRIMXjnqHMcSOgDz8NhapfHBUUabAFnVyoe51OhPSBGq4yjz76qOnXJX1p6URRvy7ri0d5adhUdYVT9zn\/uuqmo5ME9Q1Xlyid2OokWScK\/nR6ri8nfWnr1zzdXFFfguoqoQBLX4pKk9NJXyb68tBJtoI51V0XAmukLvVxV1cF\/RqX0+2w\/n8COp50XOn4UsCsfaugWl1nFDzpHizavzo+1IKpExZ9Sf+XQ+pnOta0r5RW62hpZo9pnRjqV2gdp7rPi1oztX7opPx0fxudgKnrjVqONOKXRtLS\/X7SG0ksNK94fK366f2uljIFtrrwW58Vctf1h+q2o3ppv+n9qfepXuszQa1J3ntXg7lo\/2tZJCblpWsedUKobehY0kmgWkNUBpVFZdK2dBzpugy1LLRv397Ugqn5uTXps1GfNfoxSNeb6DNTn236nFMrqD5rQodsVtl0nKnLYlqT9ocCG6UNnbK63xRk6jNZ7yOVT+VUefV+lXVo\/rn1Wi2FCnBl5P8s0HtXnxuaryDKXx4Fd+pKFggETMehWhkVZOl9rPsBaR21svjX0fPJkyebWq21vfR+mFHarE659X2jzyt9D+u7VseHPq\/046J+oLj33ntNx0VWyq785Jasn39ZsYqltARIsbQ3KEvcCqj7R48ePdxFrOpa165dO9MHrPelqA92fchq0nNVVMv0q1zbtm1N6+iXTv1ipbz0YaqTzSeeeEJJUyZ9+eomdUqrVhsFJBoyOCWB74lObLz8lZe+4BRIab6XTBeaKi\/\/hdh6rhMgnXh46fSo15rvr4Pm6xdJnWR59VDd9aubvkx1MqUvSqVjSlsgq+Y6dnR8qduV9q0CpDPPPNPeeustNwCHBf\/TRdY6rnSdUfBlmv90POiXTaXVOl5CHYfpHdNKp5MtpdGxqONIJ9X6hVR5hW5XJ9f6NVrptFzHiY4b5aG8NOm9oeNLk55rnjeFO1a9ZfHwGOopB+\/97i+\/9ofep3q\/ylWTnmue3v9eWs8j1Nl7n+qY8tLqUZ5y1aTnmqdJeSpvbUPHkiY91zyVRWm86cUXX3Qny9p\/KrvyUX6a9NxLp0evfP5y6LnqrWX+NKF10DLN03Z0POm1Ju+417GjZfrMUTp91mi5P0DStpQmo8lfHq2jzzgZKj9NWdlvev\/pM1n7TNtVOfU+VbmVV15N6uamfaq66mTdK4d\/vrdPvGXa9xqcQXVQXfQZox9B1JKneiov\/+eFt56Cfe0XDQ3uf29ruY4RHSt+43DmSqt9oHRKr\/U0T1Nmv2\/SWl95+CdtX3UJrb\/2u45xLVP99ajXoUGf1lc5tT3lq+NV6fWo196Umc8\/Ly2PsSFAgBQb+4FSIBCXAuq2oi44od1t9GWiPu+6Pku\/UsZl5Sh0LAhQBgScgFrg1Bpz+eWXu9fen2bNmplardXCFNoK4qXhMTEE+L5JjP0YL7UgQIqXPUU5EYhBAd1UUCPu6Toq\/dqoriT65eymm25y1yCpq51OXGKw6BQJAQTiSEDdMdVSpEEC9Bmjzxp95uhePfoMUnfl0BaL2K8eJcyKAN83WdEibU4FCJByKsj6CCSxgLrc6EJv9WPXkNK6tkLXmOjaCnUt8XfnSGImqo4AAjkU0E1bFRB513Hos0afORohTIPVqEtgDjfB6jEuwPdNjO+g0OLF+WsCpDjfgRQ\/OQT0i2m4fs3haq++1Oripr754ZZHcp76qas\/uq5\/UR91lVHbVl9t9eGO5LbICwEEkltA17\/4r2PTZ453XUxyyyRH7fm+SY79HCu1JECKlT0Rm+WgVAgggAACCCCAAAIIJJUAAVJS7W4qiwAC\/wnwDAEEEEAAAQQQOFCAAOlAE+YggAACCCAQ3wKUHgEEEEAg2wIESNmmY0UEEEAAAQQQQACB3BZgewhEW4AAKdrC5I8AAggggAACCCCAAAJxI5CHAVLcGFFQBBBAIKkEevfubVOmTElz0j1nRo4caddee60VK1YsT2xatmxpX375pZv0XIXQo+Z99NFHVrt2bc3K8nTYYYeZhhNu0aJFltfN7Aq6d4989ZjZdZSuatWq1q9fPxs1apRNmjTJ7R896rXuCxRuXwwaNMil0z5VHkwIIIAAAhkLECBlbEQKBLIuwBoIJIDA7t27Tfe42rJli\/knVa1y5cp20UUXmU7yS5curVlxP9WsWdPuu+8+q1evnuXPnz+m6nPBBRfY\/\/73P+vcubOVKVPGli9fbrNmzbLVq1db2bJlTfcFevvtt+2oo46KqXJTGAQQQCAeBQiQ4nGvUWYEEEAgFwTWrFljV1xxhbVv3z7VdPLJJ5taaXRfkiZNmljHjh1zoTQZb2Lq1KmunGeffbYtWrQo4xVCUigoCgQCIXPz\/qWCo6uuusq11n322Wd22mmnmebpfmMKjK655hpbvHixVa9e3XT\/s+y2nuV9TSkBAgggEBsCBEixsR8oBQIIIBA3AgqMXnvtNXdSXrhwYVPXtrgpfJwVtH79+i4YKlSokI0ZM8YeeOAB27ZtW6pa\/Pbbb\/bEE0\/Y+vXrrVq1aq41KVUCXmRFgLQIIICAESBxECCAAAIIZFlg48aNtnLlSreev4vdoEGD3HVBat3QtTG61mbcuHF2+eWXu7S6TkbXLmnZ5MmT7bvvvrMvvvjCtXxomUvk+1OgQAG3roIDpdU1Ny+99JLrZuZL5p4qUEvrGiS1cr3\/\/vs2ceJEd02OHpWPAhCtrGt03nvvPRdglChRwgYMGODqoTy1XJOe6\/qkCRMmpOShbm3HH3+8Fh8wKW9tQ9uSg+pw6aWXHpAuvRkdOnSwChUq2Nq1a2348OFpJp0+fbpNmzbNdYUsWbJkmum8BSrbwIEDTftGriqfyvnGG29YaH20Dy6++GLTdWfy99LK87zzzvOydI9ZSetW4A8CCOSiAJvKrAABUmalSIcAAgggkCkBtSr16NHD9Dhv3jzbsGGDLVy40AU1Tz75pLt2SdfNLF261ObPn++u9znzzDNNJ+y6vsbbiE62H374YVNQoaBlyZIlpqlx48bWp08fU6uKlza9Rw1gcNttt1mNGjVMgd3s2bNt+\/bt1rRpUxcItW3b1lasWGFz5sxxrTM7d+505dJrpVfe6rb30EMP2ZFHHmk7duww5aGgpU6dOvbggw+6Vh6l8yblqSBL29C2lH7v3r3Ws2dPU7dEL11Gj0cccYQFAgHXWifL9NLfc889dsopp5ge00vnla158+bOQWVT3rrmTLa33367tW7dOiWLG264we0D7TP569onucjzuuuusyuvvDJbaVNW4gkCCCAQYwIESDG2QzJTHNIggAACeS2gEdUOOeQQVwwFP+7Jv38KFixof\/\/9t11\/\/fWmgEDXyYwfP96dZB9++OG2adMme\/zxx11QoeVXX321G3SgUaNGLvD5Nxvr0qWLHXPMMW6gCAVWuu6me\/fubvQ8DRqRmQDppJNOctfs7Nu3z9566y3r1KmTK0fXrl3dIAc66VcriK6pUvc1BXMKFF544QVTq5KCpNq1a9uFF15oxYsXt++\/\/960roI2BU1q1cmXL5+pXM2aNXNFV4uaXivvH3\/8MSX9WWedZaNHjzYFey5hBn+03TJlyrhUCiTdkxz+UdApR+X7zTffmMqk1j7tB+0n1Vfl9lqRtE9OOOEEU9CoYFX1Uno5qi779+9PCfiykjaH1WB1BBBAIKoCBEhR5SVzBBDIogDJY1xAJ9hqgdDodRoUQAHFV199dUCpf\/nlF1OrhLdAAdWxxx5rCiaU\/pNPPvEWuXTqqrZr1y7XQqPuX1p43HHHuVYiBSUff\/yxZrlJ19yMGDHCnbS7Gen80Ym+Aptff\/3VNAqcl1Tlfvfdd12LkgICb5vecv\/jqaeeahq1Ty1G6jKndb3lzz77rGtNUsChwSs0Xy0zGhFP1wSpXl56\/7VbSpcXk1qv1GVPZVKXOZXJK4fmaVQ8vZaJHkuVKmVFixY1BY3r1q3TrJSpf\/\/+puBJgaRmZiWt0jMhgAACsSpAgBSre4ZyIYAAAnksoAv+dV2OrjnxJrU6PProo24obJ00K9D59ttvU5VUXcnUZc0\/U60LCiI0wICuefEv0\/Pff\/\/ddIKu1hedxCvA0PYVNKlLl9L4J81TXv554Z6rlUutHOpG5g8GlFatWh06dHAtWf5gTsv8k7qdaYQ7pdHkX6Y8586d67rBNWzY0C3So4IyBVQzZsxw8\/75Yy4g++OPP7yXuf74888\/m1q+Tj\/9dBfYKWjt1auXG6592LBhrsXOX6glS5a4658UMGm\/qyVP13OFu14sK2n92+A5AgggEGsCBEixtkcoDwIIIBAjAgqAwt0HafHixabhptVyoK5oocVVgKRrVPzz1WqhLnFqgdLQ4RoMwD\/dcccdbhhrpVFgpIAkEAiYAqS\/\/vrLn5V7rmBK1\/a4F2n8URc1dWdTPRSspJEsw9kK2pRI+fnL7D3XvYdUZwWASuOVXWVUAKV1\/VNoS4x\/mf+58lRwp3nqtqjHSEy1atUytYSpVe7pp5923SDbtGljFStWdN7+baxatcpeeeUVFyTJUtcm3XnnnW7\/q3VM98LSPtU6WUmr9EwJJkB1EEggAQKkBNqZVAUBBBCIpEBa90HSNSy6XmfmzJlZ3pwGbmjQoIGpVSZ0yszoa1neYARXUOAWWma9VsChoCiCm3JZaRALL7DTNtzMdP7oWiqNlPfyyy9bWl0G1dVRXeOaNm3qRrzTqH9qGbrkkktcdzmNhhe6iQkTJtj555\/vrhtT10kFzQpkdUNdjUioa5O8ICkraUO3w2sEEEAgVgRCA6RYKRflQAABBBBIIAGd6HutQd26dTN17Upr0mh2XuuJTsR1\/U8oha5lyigo+fPPP90AD2p9UQtWaB6Zfe21hn344Yfplltd13SDWq\/salHyAgf\/tlQe\/+v0nquLnvKrVatWmkGPt7481RVO3d\/Ctbopna6nUpCk\/aHR6jTinVqSNDiDlqc1qTujrvtSd7x27dqZblyrbpdqIdM1V2qB8tbNSlpvHR4RQACBWBIgQIqlvUFZoixA9gggkFcCChw0ep2ChkMPPTTDYqj1RAGOAqSjjz76gPTKQ3kdsMA3Qyfvui4mEAiYroEKDVY0T8GBJg3m4Fs11dMFCxaYurqp5Ss0j1QJ\/32hYENBglqc\/IGDFmt95aPnmZk+\/\/xzU7CjAE\/d2dJaRwNnqD7qTqhrwrygLjS9Wulkqm5+ag3yL1fgpGu2\/PM0XLvuUzV48GDzuhpquVoP1b1S+SjgU\/myklZ5MCGAAAKxKkCAFKt7hnIhgAACWRGI8bQKkDTktU7OdSJ92GGHpSqxWpXUPUtdxHQvHy38+uuv3X2JdO8hLdc8Teo+pjzUXU8YvMTCAAAEF0lEQVSv05s0qISGBNfADxqe20urQEVdBXVir2uFdMLvLVPLlK7H8V6rXOpuqADkxhtvNK3rLVNQoWuRJk2aZLqeR\/P1XMNya6AGBTVKo\/madE8h5aPnmZnkpsET1Pp24oknmrrDhQaGCo5uuukmF8Bou0OHDk0z682bN7vrjNQqp\/W8hGp1Uh4amdCbp0cNhqFAU4NmdO7cWbNSJg3BrhYrdbnTdrOSNiUTniCAAAIxKJAvBstEkRBAAAEEElBA18boJFotK2p9GDJkiCm4UAuO7oWklggFKhpdTtXXfAVM6k6n5bpX0aBBg9wAAwpgdG8epUtvUuvH2LFj3fDiXh7aprqLqauYgqM333zTjS6nFiu1cmlYaw0koa5+um+TyqQhwdU6o3szqVxaR60qqoOuQ1IQpvkqiwKKZ555xt3bScveeecdU7lVfq2v5UqX2UnbUPc+tWIpqBk1apRpnuqhbeoaIHnoflQafl11SivviRMnmoI9tQbdf\/\/9pjqobLqnkVrqNCKfgrEqVaq4LKZNm2Yalj0QCLhudaqDtqvtq5tdIBBwyzU6XlbSusyz8IekCCCAQG4KECDlpjbbQgABBJJYQCfuunmsTrLV6qBWCQUQOllXcPLiiy\/aXXfdZf4A4qmnnrLnn3\/edTPTSXvdunXd4AIffPCBuxltZjiVh25Mu2zZMjdSm7ape\/bo3kgakU0tRMpH21W+uheQAg4FR+rKp2Vqlbnvvvvc0NhqGVIrUJ06dVxrjFqM1LLk5aP0Gg78lltuMQ1prhYptXqVL1\/eNAiCus0pTVYmBZQaNVD3hNLofZ5dmTJlXMCjIExBnbabXr5qkdKIgbq2Senkqeub1KVRgzcoYFKApJYh1VFpdK8nBYQKrOQiPwW5Gspd+0a+SqcpK2mVngkBBAyCGBTIF4NlokgIIIAAAnkooJYTXfDvDTqQlaL07NnTjYamgCLcero2RyfUug+PhozWdnSzUXV\/UyuNgpTQ9ZSXWl6UXpO6eimYUvnat29vU6dOdavoUa81X4GAm\/nvH92vSSOx6Zogb5tqAVHLx79J3INam5R\/q1atXD3UUuIWBP+ou95ll13m5isPpVF3wL59+7qb3QaTpPqn4dBvvvlmU6uP0utRQY5aefRa66VaIYMXasnq06eP6d5NclAeqs+ZZ55pCqBkG5qF9ofSaZ96yxREqTVN7lqmR41ip6Hb1Xonw06dOrlgUOton7z11lum7Wh73jraZ9o3SuNNWUnrrcMjAgggEGsCBEiR2iPkgwACCCCAAAIIIIAAAnEvQIAU97uQCiAQfQG2gAACCCCAAAIIJIsAAVKy7GnqiQACCCAQToB5CCCAAAIIpBIgQErFwQsEEEAAAQQQQCBRBKgHAghkR+D\/AQAA\/\/++LuerAAAABklEQVQDAK6d6hK5NUTVAAAAAElFTkSuQmCC","height":337,"width":560}}
%---
