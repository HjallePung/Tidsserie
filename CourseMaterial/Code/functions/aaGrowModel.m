function [bestModel, bestScore, bestInfo, currentInfo] = ...
    aaGrowModel(data, addAR, highestOrder, existingModel)

    data = data(:);

    if nargin < 4
        existingModel = [];
    end

    % Settings
    alpha = 0.05;
    lambda = 0.25;

    % Initialize model
    if isempty(existingModel)

        A0 = 1;
        C0 = 1;

        freeA0 = false;
        freeC0 = false;

        Ts = 1;

    else

        A0 = existingModel.A(:).';
        C0 = existingModel.C(:).';

        freeA0 = false(size(A0));
        freeC0 = false(size(C0));

        Ts = existingModel.Ts;

        % Only access active polynomials
        if length(A0) > 1
            freeA0 = logical(existingModel.Structure.A.Free);
        end

        if length(C0) > 1
            freeC0 = logical(existingModel.Structure.C.Free);
        end

    end

    freeA0 = freeA0(:).';
    freeC0 = freeC0(:).';

    % Leading coefficients must remain fixed
    freeA0(1) = false;
    freeC0(1) = false;

    % Ensure all models use identical residual samples
    maxLag = highestOrder;

    if max(length(A0)-1, length(C0)-1) > maxLag
        error('Existing model exceeds highestOrder.');
    end

    % Whiteness test horizons
    K = unique([25, max(25, highestOrder)]);

    if length(data) - maxLag <= max(K)
        error('Insufficient data for selected test horizons.');
    end

    if any(~isfinite(data))
        error('Input data contains NaN or Inf.');
    end

    % Evaluate current model
    [currentScore, currentInfo] = ...
        evaluateModel(A0, C0, freeA0, freeC0);

    % Evaluation-only mode
    if isempty(addAR)

        bestModel = existingModel;
        bestScore = currentScore;
        bestInfo = currentInfo;

        return

    end

    % Initialize best candidate
    bestModel = [];
    bestScore = -Inf;

    bestInfo = currentInfo;
    bestInfo.objective = Inf;

    failedModels = 0;
    firstError = '';

    % Adding another parameter must leave valid degrees of freedom
    if currentInfo.nParameters + 1 >= min(K)
        return
    end

    % Try adding a parameter at every possible lag
    for k = 1:highestOrder

        A = A0;
        C = C0;

        freeA = freeA0;
        freeC = freeC0;

        idx = k + 1;

        if addAR

            % Skip existing AR parameters
            if idx <= length(A) && ...
                    (freeA(idx) || A(idx) ~= 0)
                continue
            end

            % Extend AR polynomial
            if idx > length(A)

                A(idx) = 0;
                freeA(idx) = false;

            end

            freeA(idx) = true;

        else

            % Skip existing MA parameters
            if idx <= length(C) && ...
                    (freeC(idx) || C(idx) ~= 0)
                continue
            end

            % Extend MA polynomial
            if idx > length(C)

                C(idx) = 0;
                freeC(idx) = false;

            end

            freeC(idx) = true;

        end

        try

            % Construct candidate model
            modelinit = idpoly(A, [], C, 'Ts', Ts);

            % Set free parameters for active polynomials
            if length(A) > 1
                modelinit.Structure.A.Free = freeA;
            end

            if length(C) > 1
                modelinit.Structure.C.Free = freeC;
            end

            % Estimate model
            candidate = pem(data, modelinit);

        catch ME

            failedModels = failedModels + 1;

            if isempty(firstError)
                firstError = ME.message;
            end

            continue

        end

        % Evaluate estimated model
        [score, info] = evaluateModel( ...
            candidate.A, candidate.C, freeA, freeC);

        info.addAR = addAR;
        info.addedLag = k;

        % Keep candidate with lowest objective
        if info.objective < bestInfo.objective

            bestModel = candidate;
            bestScore = score;
            bestInfo = info;

        end

    end

    % Report failed estimations
    if failedModels > 0

        warning(['%d candidate models failed.\n' ...
                 'First error: %s'], ...
                 failedModels, firstError);

    end


    % =========================================================
    % Internal model evaluation function
    % =========================================================

    function [score, info] = evaluateModel(A, C, freeA, freeC)

        score = -Inf;

        info = struct( ...
            'objective', Inf, ...
            'BIC', Inf, ...
            'variance', Inf, ...
            'MSE', Inf, ...
            'whiteness', -Inf, ...
            'white', false, ...
            'nParameters', nnz(freeA) + nnz(freeC), ...
            'stable', false, ...
            'invertible', false, ...
            'addAR', [], ...
            'addedLag', [], ...
            'R', Inf);

        % Check stability and invertibility
        info.stable = all(abs(roots(A)) < 1);
        info.invertible = all(abs(roots(C)) < 1);

        if ~info.stable || ~info.invertible
            return
        end

        % Calculate residuals
        e_hat = filter(A, C, data);

        % Remove identical initial samples for all models
        e_hat = e_hat(maxLag+1:end);

        if any(~isfinite(e_hat))
            return
        end

        N = length(e_hat);
        d = info.nParameters;

        % Prediction error
        mse = mean(e_hat.^2);

        if ~isfinite(mse) || mse <= 0
            return
        end

        % Bayesian Information Criterion
        BIC = N*log(mse) + d*log(N);

        % Center residuals for correlation estimates
        e = e_hat - mean(e_hat);

        denominator = sum(e.^2);

        if denominator <= 0
            return
        end

        % =====================================================
        % Calculate ACF
        % =====================================================

        L = max(K);

        rho = zeros(1, L+1);
        rho(1) = 1;

        for lag = 1:L

            rho(lag+1) = ...
                sum(e(1:N-lag).*e(1+lag:N)) ...
                / denominator;

        end

        % =====================================================
        % Calculate PACF using Durbin-Levinson recursion
        % =====================================================

        pacf = zeros(1, L);

        phi = [];
        v = 1;

        for lag = 1:L

            if v <= eps
                return
            end

            if lag == 1

                reflection = rho(2)/v;

            else

                reflection = ...
                    (rho(lag+1) - ...
                    phi*rho(lag:-1:2).')/v;

            end

            pacf(lag) = reflection;

            if lag == 1

                phi = reflection;

            else

                phi = [ ...
                    phi - reflection*fliplr(phi), ...
                    reflection];

            end

            v = v*(1-reflection^2);

        end

        % =====================================================
        % Ljung-Box and Monti tests
        % =====================================================

        ratios = zeros(1, 2*length(K));

        for j = 1:length(K)

            Kj = K(j);

            % Approximate degrees-of-freedom correction
            dof = Kj - d;

            if dof <= 0
                return
            end

            chiCrit = chi2inv(1-alpha, dof);

            lags = 1:Kj;

            % Ljung-Box statistic
            Q_LBP = N*(N+2)*sum( ...
                rho(2:Kj+1).^2./(N-lags));

            % Monti statistic
            Q_Monti = N*(N+2)*sum( ...
                pacf(1:Kj).^2./(N-lags));

            % Normalize by respective critical value
            ratios(2*j-1) = Q_LBP/chiCrit;
            ratios(2*j) = Q_Monti/chiCrit;

        end

        % Worst whiteness test
        R = max(ratios);

        if ~isfinite(R) || R < 0
            return
        end

        % Whiteness score
        score = 1/(1+R);

        % Penalize models failing whiteness tests
        penalty = lambda*log(max(1, R));

        % Combined objective
        J = BIC/N + penalty;

        % Store model information
        info.objective = J;
        info.BIC = BIC;
        info.variance = var(e_hat);
        info.MSE = mse;
        info.whiteness = score;
        info.white = R < 1;
        info.R = R;

    end

end