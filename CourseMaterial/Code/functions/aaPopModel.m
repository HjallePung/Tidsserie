function [bestModel, bestScore, bestInfo, currentInfo] = ...
    aaPopModel(data, popAR, highestOrder, existingModel)

    data = data(:);

    if nargin < 4
        existingModel = [];
    end

    % Evaluate current model using the same objective as aaGrowModel
    [~, ~, ~, currentInfo] = ...
        aaGrowModel(data, [], highestOrder, existingModel);

    % Initialize best candidate
    bestModel = [];
    bestScore = -Inf;

    bestInfo = currentInfo;
    bestInfo.objective = Inf;
    bestInfo.removedLag = [];
    bestInfo.popAR = popAR;

    % Nothing to remove from an empty model
    if isempty(existingModel)
        return
    end

    % Extract existing polynomials
    A0 = existingModel.A(:).';
    C0 = existingModel.C(:).';

    freeA0 = false(size(A0));
    freeC0 = false(size(C0));

    Ts = existingModel.Ts;

    % Extract free parameter masks
    if length(A0) > 1
        freeA0 = logical(existingModel.Structure.A.Free);
    end

    if length(C0) > 1
        freeC0 = logical(existingModel.Structure.C.Free);
    end

    freeA0 = freeA0(:).';
    freeC0 = freeC0(:).';

    % Leading coefficients must remain fixed
    freeA0(1) = false;
    freeC0(1) = false;

    % Identify parameters available for removal
    if popAR
        candidates = find(freeA0);
    else
        candidates = find(freeC0);
    end

    failedModels = 0;
    firstError = '';

    % Try removing every available parameter
    for idx = candidates

        A = A0;
        C = C0;

        freeA = freeA0;
        freeC = freeC0;

        % Remove selected parameter
        if popAR

            A(idx) = 0;
            freeA(idx) = false;

        else

            C(idx) = 0;
            freeC(idx) = false;

        end

        % Remove trailing fixed zeros
        lastA = find(A ~= 0 | freeA, 1, 'last');
        lastC = find(C ~= 0 | freeC, 1, 'last');

        A = A(1:lastA);
        C = C(1:lastC);

        freeA = freeA(1:lastA);
        freeC = freeC(1:lastC);

        try

            % Construct reduced model
            modelinit = idpoly(A, [], C, 'Ts', Ts);

            % Apply free parameter masks
            if length(A) > 1
                modelinit.Structure.A.Free = freeA;
            end

            if length(C) > 1
                modelinit.Structure.C.Free = freeC;
            end

            % Retain initial noise variance
            modelinit.NoiseVariance = ...
                existingModel.NoiseVariance;

            % Reestimate remaining parameters
            if nnz(freeA) + nnz(freeC) > 0

                candidate = pem(data, modelinit);

            else

                % No free parameters remain
                candidate = modelinit;

                e_hat = filter(A, C, data);
                e_hat = e_hat(highestOrder+1:end);

                noiseVariance = mean(e_hat.^2);

                if isfinite(noiseVariance) && noiseVariance > 0
                    candidate.NoiseVariance = noiseVariance;
                end

            end

            % Evaluate using exactly the same objective as aaGrowModel
            [~, score, ~, info] = ...
                aaGrowModel(data, [], highestOrder, candidate);

            % Store removal information
            info.popAR = popAR;
            info.removedLag = idx - 1;

            % Keep candidate with lowest objective
            if info.objective < bestInfo.objective

                bestModel = candidate;
                bestScore = score;
                bestInfo = info;

            end

        catch ME

            failedModels = failedModels + 1;

            if isempty(firstError)
                firstError = ME.message;
            end

        end

    end

    % Report failed estimations
    if failedModels > 0

        warning(['%d removal candidates failed.\n' ...
                 'First error: %s'], ...
                 failedModels, firstError);

    end

end