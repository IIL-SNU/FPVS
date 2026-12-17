function prepare_dataset(rawDir, objDir, saveDir, stained)
% Combine raw FPM stacks with their labels into the .mat tiles used by FPVS.
%   rawDir   raw FPM stacks (variables: data, metadata)
%   objDir   stained = false: FPM reconstructions (complex obj)
%            stained = true:  registered 8-channel obj (1-3: RGB stain, 5: phase),
%                             named FULLFOV_FPM_<3-digit raw index>*.mat
%   saveDir  output folder (variables: obj, data, cropR)

if ~exist(saveDir, 'dir')
    mkdir(saveDir);
end

objFiles = dir(fullfile(objDir, '*.mat'));
rawFiles = dir(fullfile(rawDir, '*.mat'));

for m = 1:length(objFiles)
    name = objFiles(m).name;
    label = load(fullfile(objDir, name), 'obj');

    if stained
        obj = single(label.obj);
        rawIdx = str2double(extractBefore(extractAfter(name, 'FULLFOV_FPM_'), 4));
    else
        field = single(label.obj);
        obj = zeros(600, 600, 8);
        obj(:,:,1) = abs(field) ./ max(abs(field(:)));
        obj(:,:,5) = angle(field);
        rawIdx = m;
    end

    raw = load(fullfile(rawDir, rawFiles(rawIdx).name));
    data = raw.data;
    cropR = crop_regions(raw.metadata);
    save(fullfile(saveDir, name), 'obj', 'data', 'cropR');
end
end


function cropR = crop_regions(metadata)
% Fourier-space crop of each LED: [yStart, yEnd, xStart, xEnd].
mag = 3.3;
nRaw = 200;
nObj = 600;

freq = metadata.source_list.na_init ./ metadata.illumination.wavelength;
shift = round(freq * nRaw * metadata.camera.pixelSize / mag);
start = floor(nObj/2) + 1 - floor(nRaw/2) + shift;
cropR = [start(:,2), start(:,2)+nRaw-1, start(:,1), start(:,1)+nRaw-1];
end
